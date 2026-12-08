# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end build, CLI, C/C++ SDK, and reference parity tests for MGP-STR."""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from families.mgp_str.model import BPE_REPOSITORY, BPE_REVISION, WP_REPOSITORY, WP_REVISION
from families.mgp_str.reference.prepare import EXPECTED_EXTERNAL_FILES
from families.mgp_str.tests.common import (
    CASES,
    FAMILY,
    asset_path,
    load_pinned_processor,
    parametrize_cases,
    require_case_or_other_owner,
    required_path,
    resolve_checkpoint,
    strict_fp32_cuda,
)
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

# Per-precision logit parity bounds across the 5 scene-text word fixtures (2,182,059 logits/image):
# - Native vs unmodified FP32 checkpoint: fp32 <= 1.0e-3, fp16 <= 2.0e-1, bf16 <= 1.15
# - Native vs weight-matched FP32 PyTorch (isolating graph arithmetic across all 3 variants): <= 1.0e-3
_LOGIT_MAX_ABS_TOL = {
    "fp32": 1.0e-3,
    "fp16": 2.0e-1,
    "bf16": 1.15,
}
_GRAPH_ARITH_MAX_ABS_TOL = 1.0e-3


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        parametrize_cases(metafunc, "case_name")


def _runtime_paths() -> tuple[Path, Path]:
    binary = required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    return binary, runtime_root


def _env(runtime_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        v for v in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if v
    )
    return env


def _build_bundle(checkpoint: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
        )
    )


def _run_cli(
    binary: Path, runtime_root: Path, bundle: Path, image: Path, *extra: str, prompt: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--image",
            str(image),
            "--prompt",
            prompt,
            *extra,
        ],
        capture_output=True,
        text=True,
        env=_env(runtime_root),
        timeout=600,
    )


def _parse_cli_payload(completed: subprocess.CompletedProcess[str]) -> dict:
    record_evidence(
        "native_process",
        {
            "argv": completed.args,
            "stdout": (completed.stdout or "")[-4096:],
            "stderr": (completed.stderr or "")[-16384:],
            "returncode": completed.returncode,
        },
    )
    assert completed.returncode == 0, completed.stderr[-2000:] + completed.stdout[-2000:]
    payloads = [
        json.loads(line[line.find("{") :]) for line in completed.stdout.splitlines() if "{" in line
    ]
    assert len(payloads) == 1, f"unexpected CLI output: {completed.stdout[-1000:]}"
    return payloads[0]


def _run_sdk_consumers(
    runtime_root: Path, bundle: Path, images: list[Path], tmp_path: Path
) -> list[list[dict]]:
    import numpy as np
    from PIL import Image

    native_build = required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    args: list[str] = []
    for idx, image in enumerate(images):
        pixels = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32) / np.float32(255.0)
        raw = tmp_path / f"sdk_{idx}_{image.stem}.rgb.f32"
        np.ascontiguousarray(pixels).tofile(raw)
        args += [str(raw), str(pixels.shape[0]), str(pixels.shape[1])]

    all_results: list[list[dict]] = []
    for lang in ("c", "cpp"):
        consumer = native_build / f"test_{FAMILY}_sdk_{lang}"
        assert consumer.is_file(), f"missing SDK consumer binary: {consumer}"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root), *args],
            check=True,
            capture_output=True,
            text=True,
            env=_env(runtime_root),
            timeout=600,
        )
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(lines) == len(images), f"{lang} SDK consumer returned {len(lines)} lines"
        parsed = []
        for line in lines:
            item = json.loads(line)
            assert item["task"] == "images_text_to_text"
            assert item["token_ids"] == []
            parsed.append(
                {
                    "token_ids": item["token_ids"],
                    "text": bytes.fromhex(item["text_hex"]).decode("utf-8"),
                }
            )
        all_results.append(parsed)
    return all_results


def _record_pair_comparison(
    tmp_path: Path, label: str, native_obj: dict, reference_obj: dict, checks: list[dict]
) -> None:
    if not evidence_enabled():
        return
    native_file = tmp_path / f"{label}-native.json"
    ref_file = tmp_path / f"{label}-reference.json"
    native_file.write_text(json.dumps(native_obj, ensure_ascii=False) + "\n", encoding="utf-8")
    ref_file.write_text(json.dumps(reference_obj, ensure_ascii=False) + "\n", encoding="utf-8")
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": ref_file,
            "checks": [dict(c, scope="independent_reference") for c in checks],
        },
    )


def _read_bundle_section(bundle_path: Path, section_name: str) -> bytes:
    with bundle_path.open("rb") as handle:
        assert handle.read(8) == b"BUNDLE\x01\x00"
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len).decode("utf-8"))
        entry = header["sections"][section_name]
        handle.seek(16 + header_len + int(entry["offset"]))
        return handle.read(int(entry["length"]))


def _measure_native_logits(
    runtime_root: Path, runtime_json_bytes: bytes, plan_bytes: bytes, rgb_u8
) -> tuple:
    import numpy as np
    import tensorrt as trt
    import torch

    native_build = required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    helper = native_build / f"test_{FAMILY}_native_logits"
    assert helper.is_file(), f"missing native preprocess helper: {helper}"

    stdin_payload = runtime_json_bytes + np.ascontiguousarray(rgb_u8, dtype=np.uint8).tobytes()
    completed = subprocess.run(
        [
            str(helper),
            str(len(runtime_json_bytes)),
            str(rgb_u8.shape[0]),
            str(rgb_u8.shape[1]),
        ],
        input=stdin_payload,
        check=True,
        capture_output=True,
        env=_env(runtime_root),
        timeout=120,
    )
    assert len(completed.stdout) == 1 * 3 * 32 * 128 * 4
    native_pixels = np.frombuffer(completed.stdout, dtype=np.float32).copy().reshape(1, 3, 32, 128)

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    inp_gpu = torch.from_numpy(native_pixels).cuda()
    context.set_tensor_address("pixel_values", int(inp_gpu.data_ptr()))
    outs: dict[str, torch.Tensor] = {}
    for name, want_shape in (
        ("char_logits", (1, 27, 38)),
        ("bpe_logits", (1, 27, 50257)),
        ("wp_logits", (1, 27, 30522)),
    ):
        assert engine.get_tensor_dtype(name) == trt.float32
        shape = tuple(int(d) for d in context.get_tensor_shape(name))
        assert shape == want_shape
        outs[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
        context.set_tensor_address(name, int(outs[name].data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(int(stream.cuda_stream))
    stream.synchronize()
    return (
        outs["char_logits"].cpu().numpy(),
        outs["bpe_logits"].cpu().numpy(),
        outs["wp_logits"].cpu().numpy(),
    )


def _verify_bundle_notices(bundle_path: Path) -> None:
    with bundle_path.open("rb") as handle:
        assert handle.read(8) == b"BUNDLE\x01\x00"
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len).decode("utf-8"))
        sections = header["sections"]
        for req_sec in (
            "model.plan",
            "runtime.json",
            "vocabularies.json",
            "vocabulary_provenance.json",
            "NOTICE",
            "APACHE_LICENSE_2_0.txt",
        ):
            assert req_sec in sections and int(sections[req_sec]["length"]) > 0, req_sec


def _build_weight_matched_ref_model(checkpoint: Path, precision: str):
    import torch
    from transformers import MgpstrForSceneTextRecognition

    model = MgpstrForSceneTextRecognition.from_pretrained(
        str(checkpoint), dtype=torch.float32, local_files_only=True
    ).eval()
    if precision in ("fp16", "bf16"):
        round_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        with torch.no_grad():
            for name, param in model.named_parameters():
                if (
                    not name.endswith(".bias")
                    and not name.startswith("mgp_str.embeddings.")
                    and "norm" not in name
                ):
                    param.copy_(param.to(round_dtype).to(torch.float32))
    return model.to("cuda")


@pytest.mark.e2e
def test_official_checkpoint_e2e(
    case_name: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    require_case_or_other_owner(case_name, request)
    _, manifest, case = CASES[case_name]
    precision = manifest["precision"]
    logit_tol = _LOGIT_MAX_ABS_TOL[precision]

    with evidence_stage("checkpoint"):
        checkpoint = resolve_checkpoint(manifest, work_dir=tmp_path)
        expected_deps = [
            {"repo_id": BPE_REPOSITORY, "revision": BPE_REVISION},
            {"repo_id": WP_REPOSITORY, "revision": WP_REVISION},
        ]
        assert manifest["hf_dependencies"] == expected_deps
        assert manifest["external_files"] == EXPECTED_EXTERNAL_FILES
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": precision,
        },
    )
    record_evidence(
        "thresholds",
        {
            "text_mismatch": 0,
            "logit_max_abs_max": logit_tol,
            "graph_arithmetic_max_abs_max": _GRAPH_ARITH_MAX_ABS_TOL,
        },
    )

    binary, runtime_root = _runtime_paths()
    assert Path(manifest["bundle"]).name == manifest["bundle"]
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build_bundle(checkpoint, bundle, manifest)
        _verify_bundle_notices(bundle)
    runtime_json_bytes = _read_bundle_section(bundle, "runtime.json")
    plan_bytes = _read_bundle_section(bundle, "model.plan")
    record_evidence("bundle", {"path": str(bundle), "precision": precision})

    import numpy as np
    from PIL import Image
    from transformers import MgpstrForSceneTextRecognition

    with strict_fp32_cuda() as torch:
        processor = load_pinned_processor(checkpoint, expected_deps)
        ref_model = (
            MgpstrForSceneTextRecognition.from_pretrained(
                str(checkpoint), dtype=torch.float32, local_files_only=True
            )
            .eval()
            .to("cuda")
        )
        matched_ref_model = (
            ref_model
            if precision == "fp32"
            else _build_weight_matched_ref_model(checkpoint, precision)
        )

        input_files: dict[str, Path] = {}
        views: list[dict] = []
        native_lines: list[dict] = []
        reference_lines: list[dict] = []
        expected_texts: dict[str, str] = {}

        for idx, raw in enumerate(case["test_images"]):
            image_file = asset_path(raw)
            input_files[Path(raw).stem] = image_file
            rgb = Image.open(image_file).convert("RGB")
            rgb_u8 = np.asarray(rgb, dtype=np.uint8)

            with evidence_stage("reference"), torch.no_grad():
                pixels = processor(images=rgb, return_tensors="pt").pixel_values.to("cuda")
                ref_logits = ref_model(pixels).logits
                ref_decoded = processor.batch_decode(tuple(t.cpu() for t in ref_logits))
                reference_text = ref_decoded["generated_text"][0]
                ref_np = tuple(t.cpu().numpy() for t in ref_logits)
                matched_np = (
                    ref_np
                    if precision == "fp32"
                    else tuple(t.cpu().numpy() for t in matched_ref_model(pixels).logits)
                )

            with evidence_stage("native"):
                payload = _parse_cli_payload(_run_cli(binary, runtime_root, bundle, image_file))
                native_text = payload["text"]
                native_logits = _measure_native_logits(
                    runtime_root, runtime_json_bytes, plan_bytes, rgb_u8
                )

            assert len(native_logits) == 3 and len(ref_np) == 3 and len(matched_np) == 3
            head_diffs: list[float] = []
            graph_diffs: list[float] = []
            for n_arr, r_arr, m_arr in zip(native_logits, ref_np, matched_np):
                assert (
                    n_arr.dtype == np.float32
                    and r_arr.dtype == np.float32
                    and m_arr.dtype == np.float32
                )
                assert n_arr.shape == r_arr.shape == m_arr.shape
                assert (
                    np.isfinite(n_arr).all()
                    and np.isfinite(r_arr).all()
                    and np.isfinite(m_arr).all()
                )
                head_diffs.append(float(np.max(np.abs(n_arr - r_arr))))
                graph_diffs.append(float(np.max(np.abs(n_arr - m_arr))))
            max_logit_err = max(head_diffs)
            max_graph_err = max(graph_diffs)
            native_lines.append(
                {
                    "image": raw,
                    "text": native_text,
                    "token_ids": payload["token_ids"],
                    "logit_max_abs": max_logit_err,
                    "graph_arithmetic_max_abs": max_graph_err,
                }
            )
            reference_lines.append(
                {
                    "image": raw,
                    "reference_text": reference_text,
                    "char_pred": ref_decoded["char_preds"][0],
                    "bpe_pred": ref_decoded["bpe_preds"][0],
                    "wp_pred": ref_decoded["wp_preds"][0],
                }
            )
            views.append(
                {
                    "title": raw,
                    "image": image_file,
                    "caption": (
                        f"native={native_text!r}, reference={reference_text!r}, "
                        f"max_abs={max_logit_err:.3e}, graph_abs={max_graph_err:.3e}"
                    ),
                }
            )
            record_evidence("inputs", {"prompt": "", **input_files})
            record_evidence(
                "native",
                {
                    "text": "\n".join(item["text"] for item in native_lines),
                    "lines": native_lines,
                },
            )
            record_evidence(
                "reference",
                {
                    "mode": "hf_transformers",
                    "reference_text": "\n".join(item["reference_text"] for item in reference_lines),
                    "lines": reference_lines,
                },
            )
            record_evidence("views", views)

            text_mismatch = int(native_text != reference_text)
            _record_pair_comparison(
                tmp_path,
                f"word-{idx}-{Path(raw).stem}",
                {
                    "image": raw,
                    "text": native_text,
                    "logit_max_abs": max_logit_err,
                    "graph_arithmetic_max_abs": max_graph_err,
                },
                {"image": raw, "reference_text": reference_text},
                [
                    {
                        "name": "text_mismatch",
                        "label": "Recognized text mismatch",
                        "actual": text_mismatch,
                        "operator": "==",
                        "expected": 0,
                        "passed": text_mismatch == 0,
                    },
                    {
                        "name": "max_abs_error",
                        "label": "Max absolute logit difference vs FP32 checkpoint",
                        "actual": max_logit_err,
                        "operator": "<=",
                        "expected": logit_tol,
                        "passed": max_logit_err <= logit_tol,
                    },
                    {
                        "name": "graph_arithmetic_max_abs",
                        "label": "Max absolute logit difference vs weight-matched FP32 graph",
                        "actual": max_graph_err,
                        "operator": "<=",
                        "expected": _GRAPH_ARITH_MAX_ABS_TOL,
                        "passed": max_graph_err <= _GRAPH_ARITH_MAX_ABS_TOL,
                    },
                ],
            )
            with evidence_stage("compare"):
                assert payload["token_ids"] == []
                assert native_text == reference_text, (
                    f"{raw}: native {native_text!r} != reference {reference_text!r}"
                )
                assert max_logit_err <= logit_tol, (
                    f"{raw}: max logit error {max_logit_err:.3e} > {logit_tol:.3e}"
                )
                assert max_graph_err <= _GRAPH_ARITH_MAX_ABS_TOL, (
                    f"{raw}: graph arithmetic error {max_graph_err:.3e} > {_GRAPH_ARITH_MAX_ABS_TOL:.3e}"
                )
            expected_texts[raw] = reference_text

        # Sanity-check against the human-readable word drawn in every input image.
        assert set(case["expected_text"]) == set(case["test_images"])
        gt_mismatches = sum(
            int(expected_texts[raw] != case["expected_text"][raw]) for raw in case["test_images"]
        )
        _record_pair_comparison(
            tmp_path,
            "ground-truth-words",
            {"recognized": expected_texts},
            {"expected_text": case["expected_text"]},
            [
                {
                    "name": "ground_truth_mismatch",
                    "label": "Mismatch against visible ground-truth words",
                    "actual": gt_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": gt_mismatches == 0,
                }
            ],
        )
        for raw in case["test_images"]:
            ground_truth = case["expected_text"][raw]
            assert expected_texts[raw] == ground_truth, (
                f"{raw}: recognized {expected_texts[raw]!r} != visible text {ground_truth!r}"
            )

        # Verify public C and C++ SDK consumers over multiple sequential requests on one loaded model.
        sdk_sequence = [
            case["test_images"][0],
            case["test_images"][4],
            case["test_images"][2],
            case["test_images"][0],
        ]
        expected_sdk = [{"token_ids": [], "text": expected_texts[r]} for r in sdk_sequence]
        for lang, sdk_out in zip(
            ("c", "cpp"),
            _run_sdk_consumers(
                runtime_root, bundle, [asset_path(r) for r in sdk_sequence], tmp_path
            ),
        ):
            sdk_mismatch = int(sdk_out != expected_sdk)
            _record_pair_comparison(
                tmp_path,
                f"sdk-{lang}",
                {"sequence": sdk_sequence, "results": sdk_out},
                {"sequence": sdk_sequence, "expected": expected_sdk},
                [
                    {
                        "name": f"sdk_{lang}_mismatch",
                        "label": f"Public {lang.upper()} SDK sequence mismatch",
                        "actual": sdk_mismatch,
                        "operator": "==",
                        "expected": 0,
                        "passed": sdk_mismatch == 0,
                    }
                ],
            )
            assert sdk_out == expected_sdk

        # Non-empty text prompt must be rejected explicitly, never silently ignored.
        rejected = _run_cli(
            binary,
            runtime_root,
            bundle,
            asset_path(case["test_images"][0]),
            prompt="Transcribe this image.",
        )
        assert rejected.returncode != 0
        assert "without an instruction" in (rejected.stderr + rejected.stdout)
