# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for mt5."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "mt5"
TASKS = frozenset({"conditional_text_generation"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


@cache
def _native_test_binary(name: str) -> Path:
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(str(build_dir / name), name)


def _model_dir(manifest: dict) -> tuple[Path, str | None]:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR"), None
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot), manifest["hf_revision"]


def _runtime(manifest: dict) -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return (binary, runtime_root)


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    manifest: dict,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    env = os.environ.copy()
    if int(manifest["tensor_parallel_size"]) > 1:
        mpirun = shutil.which("mpirun")
        assert mpirun, "selected multi-GPU E2E requires mpirun"
        env["TRTMC_NCCL_RENDEZVOUS"] = str(bundle.with_suffix(".nccl-rendezvous"))
        invocation = [
            mpirun,
            "--tag-output",
            "-x",
            "LD_LIBRARY_PATH",
            "-x",
            "TRTMC_NCCL_RENDEZVOUS",
            "-np",
            str(manifest["tensor_parallel_size"]),
            *invocation,
        ]
    env["LD_LIBRARY_PATH"] = ":".join(
        (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(case.get("runtime_timeout_s", 3600)),
    )
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all((payload == payloads[0] for payload in payloads))
    return payloads[0]


def test_official_checkpoint_e2e(case_name, tmp_path, request):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    if evidence_enabled():
        for key in ("image", "test_image", "audio"):
            if key in case:
                for source in (TEST_ROOT / case[key], TEST_ROOT / "data" / case[key]):
                    if source.is_file():
                        record_evidence("inputs", {key: source})
                        break
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "expected_hf_revision": manifest["hf_revision"],
            "hf_revision": None,
            "revision_status": "unresolved",
            "precision": manifest["precision"],
        },
    )
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(word in key for word in ("error", "cosine", "atol", "rtol", "snr", "rmse"))
        },
    )
    import torch
    from transformers import AutoTokenizer, MT5ForConditionalGeneration

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory, checkpoint_revision = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_revision": checkpoint_revision,
            "revision_status": "unverified"
            if checkpoint_revision is None
            else "pinned_cache_lookup",
        },
    )
    binary, runtime_root = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(matmul_precision))
    request.addfinalizer(lambda: setattr(torch.backends.cudnn, "allow_tf32", cudnn_tf32))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = (
        MT5ForConditionalGeneration.from_pretrained(directory, dtype=torch.float32)
        .eval()
        .to("cuda")
    )
    # Compare native bytes from the built bundle with an independent reference.
    # Transformers5.2 omits the original table when converting SentencePiece.
    from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2
    from tokenizers import normalizers

    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True).backend_tokenizer
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString((directory / "spiece.model").read_bytes())
    tokenizer.normalizer = normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap)
    tokenizer.save(str(tmp_path / "reference-tokenizer.json"))
    tokenizer_path = tmp_path / "bundled-tokenizer.json"
    with bundle.open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        payload_offset = stream.tell()
        section = header["sections"]["tokenizer.json"]
        stream.seek(payload_offset + section["offset"])
        tokenizer_path.write_bytes(stream.read(section["length"]))
    assert tokenizer_path.stat().st_size == section["length"]
    original = SentencePieceProcessor(model_file=str(directory / "spiece.model"))
    tokenizer_binary = _native_test_binary("test_mt5_tokenizer")
    for prompt, expected_ids in [
        ("ＡＢＣ ① ﬃ", original.encode("ＡＢＣ ① ﬃ") + [original.eos_id()]),
        ("</s>", [original.eos_id(), original.eos_id()]),
        ("", [original.eos_id()]),
    ]:
        completed = subprocess.run(
            [str(tokenizer_binary), str(tokenizer_path), prompt],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        native_tokens = json.loads(completed.stdout)
        record_evidence(
            "tokenizer_checkpoint_comparison",
            {
                "prompt": prompt,
                "native": native_tokens["ids"],
                "original_sentencepiece": expected_ids,
            },
        )
        assert native_tokens["ids"] == expected_ids
    record_evidence("thresholds", {"token_ids": "exact equality", "text": "exact equality"})
    prompts = [case["test_prompt"], *case["additional_prompts"]]
    for prompt_index, prompt in enumerate(prompts):
        record_evidence("inputs", {"prompt": prompt})
        tokenizer_binary = _native_test_binary("test_mt5_tokenizer")
        completed = subprocess.run(
            [str(tokenizer_binary), str(tokenizer_path), prompt],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        native_tokens = json.loads(completed.stdout)
        ids = tokenizer.encode(prompt).ids
        assert native_tokens["ids"] == ids
        inputs = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            generated = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=case["max_new_tokens"],
                do_sample=False,
            )
        expected = generated[0, 1:].cpu().tolist()
        actual = _run_json(
            binary,
            runtime_root,
            bundle,
            manifest,
            case,
            "run",
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(case["max_new_tokens"]),
            "--top-k",
            "1",
        )
        record_evidence("inputs", {"prompt": prompt, "input_ids": ids})
        record_evidence("native", {"prompt": prompt, **actual})
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers",
                "prompt": prompt,
                "token_ids": expected,
                "text": tokenizer.decode(expected, skip_special_tokens=True),
            },
        )
        pair = {}
        expected_result = {
            "token_ids": expected,
            "text": tokenizer.decode(expected, skip_special_tokens=True),
        }
        for role, result in (("native", actual), ("reference", expected_result)):
            path = tmp_path / f"{role}-comparison-{prompt_index}.json"
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            pair[role] = path
        record_evidence(
            "reference_comparison",
            {
                "label": f"mT5 generated tokens and text, prompt {prompt_index}",
                "scope": "independent_reference",
                "enforced": True,
                **pair,
                "checks": [
                    {
                        "name": "token_mismatch_count",
                        "scope": "independent_reference",
                        "actual": sum(a != b for a, b in zip(actual["token_ids"], expected))
                        + abs(len(actual["token_ids"]) - len(expected)),
                        "operator": "==",
                        "expected": 0,
                        "passed": actual["token_ids"] == expected,
                    },
                    {
                        "name": "text_mismatch_count",
                        "scope": "independent_reference",
                        "actual": int(actual["text"] != expected_result["text"]),
                        "operator": "==",
                        "expected": 0,
                        "passed": actual["text"] == expected_result["text"],
                    },
                ],
            },
        )
        assert actual["token_ids"] == expected
        assert actual["text"] == tokenizer.decode(expected, skip_special_tokens=True)
        for language, source in (("c", prompt), ("cpp", json.dumps(ids))):
            consumer = _native_test_binary(f"test_mt5_sdk_{language}")
            completed = subprocess.run(
                [str(consumer), str(bundle), str(runtime_root), source, str(case["max_new_tokens"])],
                capture_output=True, check=True, timeout=120,
            )
            id_line, text = completed.stdout.split(b"\n", 1)
            assert [int(value) for value in id_line.split()] == expected
            assert text.decode("utf-8") == expected_result["text"]
        print(f"mt5 native/reference token parity: {prompt!r}: {expected}")

    for prompt, arguments, message in (
        ("hello", ["--max-new-tokens", "129"], "decoder cache capacity"),
        ("hello", ["--top-k", "2"], "greedy generation only"),
        ("hello " * 150, ["--max-new-tokens", "4"], "encoder capacity"),
    ):
        with pytest.raises(subprocess.CalledProcessError) as failure:
            _run_json(
                binary, runtime_root, bundle, manifest, case, "run", "--prompt", prompt, *arguments
            )
        assert message in failure.value.stderr
