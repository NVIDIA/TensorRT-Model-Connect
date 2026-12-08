# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned LUKE entity-aware tokenizer and relation score parity through the public Task API."""

from __future__ import annotations

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "luke"
TASKS = frozenset({"text_entity_pair_to_relation_scores"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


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
    """Build source-only helpers in the configured native test tree."""
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(str(build_dir / name), name)


def _record_comparison(tmp_path, label, native, reference, checks):
    """Retain the output pair and the result of already enforced comparisons."""
    if not evidence_enabled():
        return
    import numpy as np

    paths = []
    for role, value in (("native", native), ("reference", reference)):
        if isinstance(value, np.ndarray):
            path = tmp_path / f"{label}-{role}.npz"
            np.savez_compressed(path, output=value)
        else:
            path = tmp_path / f"{label}-{role}.json"
            path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
        paths.append(path)
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict(check, scope="independent_reference") for check in checks],
        },
    )


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    from .checkpoint_identity import verify_pinned_copy

    candidate = (
        _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
        if explicit
        else Path(snapshot)
    )
    return verify_pinned_copy(candidate, Path(snapshot))


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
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
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    with evidence_stage("runtime"):
        invocation = [
            str(binary),
            command,
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            *arguments,
        ]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ":".join(
            (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
        )
        completed = subprocess.run(
            invocation,
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(case.get("runtime_timeout_s", 3600)),
        )
        record_evidence(
            "native_process",
            {
                "argv": completed.args,
                "stdout": (completed.stdout or "")[-4096:],
                "stderr": (completed.stderr or "")[-16384:],
                "returncode": completed.returncode,
            },
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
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


def _examples(case):
    for example in case["examples"]:
        text = example["text"]
        spans = []
        for role in ("subject", "object"):
            begin = text.index(example[role])
            spans.append((begin, begin + len(example[role])))
        byte_spans = [
            (len(text[:begin].encode()), len(text[:end].encode())) for begin, end in spans
        ]
        yield text, spans, dict(text=text, subject=byte_spans[0], object=byte_spans[1])


def test_native_entity_tokenization(case_name, tmp_path):
    import numpy as np
    from transformers import LukeTokenizer

    _, manifest, case = CASES[case_name]
    directory = _model_dir(manifest)
    _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    tokenizer = LukeTokenizer.from_pretrained(directory, task="entity_pair_classification")
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text(tokenizer._tokenizer.to_str())
    config = dict(
        sequence_length=manifest["max_sequence_length"],
        max_mention_length=tokenizer.max_mention_length,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        entity_markers=list(tokenizer.extra_special_tokens_ids[:2]),
    )
    for text, spans, request in _examples(case):
        expected = tokenizer(
            text,
            entity_spans=spans,
            padding="max_length",
            max_length=manifest["max_sequence_length"],
            max_entity_length=2,
            return_token_type_ids=True,
        )
        completed = subprocess.run(
            [str(_native_test_binary("test_luke_tokenizer"))],
            input=json.dumps(
                dict(**request, tokenizer_path=str(tokenizer_path), config=config),
                ensure_ascii=False,
            ),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        actual = json.loads(completed.stdout)
        assert actual["input_ids"] == expected["input_ids"]
        assert actual["attention_mask"] == expected["attention_mask"]
        assert (
            actual["entity_position_ids"]
            == np.asarray(expected["entity_position_ids"]).reshape(-1).tolist()
        )
        valid = np.asarray(expected["input_ids"]) != tokenizer.pad_token_id
        positions = np.where(valid, valid.cumsum() + tokenizer.pad_token_id, tokenizer.pad_token_id)
        assert actual["position_ids"] == positions.tolist()


def test_official_checkpoint_e2e(case_name, tmp_path):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "repo_id": manifest["hf_id"],
            "revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        },
    )
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(
                word in key
                for word in ("error", "cosine", "atol", "rtol", "snr", "rmse", "max_abs")
            )
        },
    )
    for asset_key in ("image", "test_image", "audio"):
        if asset_key in case:
            for asset_path in (TEST_ROOT / case[asset_key], TEST_ROOT / "data" / case[asset_key]):
                if asset_path.is_file():
                    record_evidence("inputs", {asset_key: asset_path})
                    break
    import numpy as np
    import torch
    from transformers import LukeTokenizer, LukeForEntityPairClassification

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
    _, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with evidence_stage("reference"):
        tokenizer = LukeTokenizer.from_pretrained(directory, task="entity_pair_classification")
    with evidence_stage("reference"):
        reference = (
            LukeForEntityPairClassification.from_pretrained(directory, dtype=torch.float32)
            .eval()
            .to("cuda")
        )
    labels = [reference.config.id2label[index] for index in range(reference.config.num_labels)]
    for text, spans, request in _examples(case):
        inputs = tokenizer(
            text,
            entity_spans=spans,
            padding="max_length",
            max_length=manifest["max_sequence_length"],
            max_entity_length=2,
            return_token_type_ids=True,
            return_tensors="pt",
        ).to("cuda")
        with evidence_stage("reference"), torch.no_grad():
            expected = reference(**inputs).logits[0].cpu().numpy()
        with evidence_stage("runtime"):
            completed = subprocess.run(
                [str(_native_test_binary("test_luke_runtime")), str(bundle), str(runtime_root)],
                input=json.dumps(request, ensure_ascii=False),
                capture_output=True,
                text=True,
                check=False,
                timeout=600,
            )
        record_evidence(
            "runtime_process",
            {
                "argv": completed.args,
                "returncode": completed.returncode,
                "stdout": (completed.stdout or "")[-4096:],
                "stderr": (completed.stderr or "")[-16384:],
            },
        )
        with evidence_stage("comparison"):
            assert completed.returncode == 0, completed.stderr + completed.stdout
        payload = json.loads(completed.stdout.splitlines()[-1])
        with evidence_stage("comparison"):
            assert payload["labels"] == labels and payload["kind"] == 1
        actual = np.asarray(payload["scores"], dtype=np.float32)
        with evidence_stage("comparison"):
            assert actual.shape == expected.shape and np.isfinite(actual).all()
        record_evidence("inputs", {"text": text, "entity_spans": spans, "request": request})
        record_evidence("native", {"labels": labels, "scores": actual})
        record_evidence(
            "reference", {"mode": "hf_transformers", "labels": labels, "scores": expected}
        )
        maximum = float(np.max(np.abs(actual - expected)))
        record_evidence(
            "metrics",
            {
                "max_abs_error": maximum,
                "native_top_class": int(np.argmax(actual)),
                "reference_top_class": int(np.argmax(expected)),
            },
        )
        # A 16-bit or quantized bundle may flip a near tie ("Alice lives in Paris." has
        # one): its score for the reference's top relation must then be within
        # ``top_class_margin`` of its own top score.
        gap = float(np.max(actual) - actual[np.argmax(expected)])
        margin = case.get("top_class_margin")
        top_check = (
            {
                "name": "top_class",
                "actual": int(np.argmax(actual)),
                "operator": "==",
                "expected": int(np.argmax(expected)),
                "passed": bool(np.argmax(actual) == np.argmax(expected)),
            }
            if margin is None
            else {
                "name": "reference_top_class_gap",
                "actual": gap,
                "operator": "<=",
                "expected": margin,
                "passed": gap <= margin,
            }
        )
        _record_comparison(
            tmp_path,
            f"relation-{len(text)}-{int(np.argmax(actual))}",
            actual,
            expected,
            [
                {
                    "name": "max_abs_error",
                    "actual": maximum,
                    "operator": "<=",
                    "expected": case["max_abs_error"],
                    "passed": maximum <= case["max_abs_error"],
                },
                top_check,
            ],
        )
        print(
            f"LUKE {text!r}: max_abs={maximum:.8g}, top-relation gap={gap:.4g}, "
            f"relation={labels[np.argmax(actual)]}"
        )
        with evidence_stage("comparison"):
            assert maximum <= case["max_abs_error"]
        with evidence_stage("comparison"):
            assert top_check["passed"], top_check
