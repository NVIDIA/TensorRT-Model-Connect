# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned official-reference parity through the native text-embedding Task API."""

from __future__ import annotations

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

from ._checkpoint import checkpoint_record

FAMILY = "jina_embeddings_v3"
TASKS = frozenset({"text_to_embedding"})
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
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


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


def test_official_checkpoint_e2e(case_name, tmp_path):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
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
    from transformers import AutoTokenizer

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
        record_evidence(
            "checkpoint",
            checkpoint_record(
                directory,
                manifest,
                local_override=bool(os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")),
            ),
        )
    binary, runtime_root = _runtime()
    with evidence_stage("reference"):
        reference_python = prepared_python(TEST_ROOT.parents[2], FAMILY, dict(os.environ))
        record_evidence(
            "reference_environment",
            {"python": str(reference_python), "requirements": TEST_ROOT / "requirements.txt"},
        )
        tokenizer = AutoTokenizer.from_pretrained(directory)
    for text in [
        "A small test.",
        "日本語の文章 中文 한국어",
        "café e\u0301 １２３\n test",
        "",
        "  trailing spaces  ",
    ]:
        completed = subprocess.run(
            [
                str(_native_test_binary("test_jina_embeddings_v3_tokenizer")),
                str(directory / "tokenizer.json"),
                text,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        with evidence_stage("comparison"):
            assert completed.returncode == 0, completed.stderr
        with evidence_stage("comparison"):
            assert json.loads(completed.stdout) == tokenizer.encode(text), repr(text)

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    reference_input = tmp_path / "reference-input.json"
    reference_output = tmp_path / "reference-output.npz"
    reference_input.write_text(json.dumps(case))
    reference_environment = os.environ.copy()
    reference_environment.pop("PYTHONPATH", None)
    reference_environment.pop("PYTHONHOME", None)
    with evidence_stage("reference"):
        completed = subprocess.run(
            [
                str(reference_python),
                str(TEST_ROOT / "reference.py"),
                str(directory),
                str(reference_input),
                str(reference_output),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=int(case.get("runtime_timeout_s", 3600)),
            env=reference_environment,
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
        with np.load(reference_output, allow_pickle=False) as archive:
            reference_values = {name: archive[name] for name in archive.files}
    # A case may relax the float32 bounds (16-bit and quantized engines).
    cosine_min = case.get("cosine_min", 0.99999)
    atol = case.get("embedding_atol", 1e-4)
    roles = {}
    for index, item in enumerate(case["inputs"]):
        expected = reference_values[f"embedding_{index}"]
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "embed",
            "--task",
            manifest["task"],
            "--text",
            item["text"],
            "--role",
            item["role"],
        )
        with evidence_stage("comparison"):
            assert payload["embedding_space"] == "jina_embeddings_v3"
        with evidence_stage("comparison"):
            assert payload["pooling"] == "mean" and payload["normalization"] == "l2"
        actual = np.asarray(payload["values"], dtype=np.float32)
        record_evidence(
            "inputs", {"input": item, "token_ids": reference_values[f"token_ids_{index}"]}
        )
        record_evidence(
            "thresholds",
            {
                "cosine_min": cosine_min,
                "embedding_atol": atol,
                "embedding_rtol": 0,
                "norm_atol": 1e-5,
            },
        )
        record_evidence("native", {"role": item["role"], "text": item["text"], "values": actual})
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers",
                "role": item["role"],
                "text": item["text"],
                "values": expected,
            },
        )
        with evidence_stage("comparison"):
            assert actual.shape == expected.shape == (1024,)
        with evidence_stage("comparison"):
            assert np.isfinite(actual).all()
        with evidence_stage("comparison"):
            assert abs(np.linalg.norm(actual) - 1) <= 1e-5
        cosine = np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected))
        with evidence_stage("comparison"):
            assert cosine >= cosine_min
        with evidence_stage("comparison"):
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
        mismatch = int(np.count_nonzero(~np.isclose(actual, expected, atol=atol, rtol=0)))
        record_evidence(
            "metrics",
            {
                "role": item["role"],
                "cosine": float(cosine),
                "max_abs_error": float(np.max(np.abs(actual - expected))),
            },
        )
        _record_comparison(
            tmp_path,
            f"embedding-{item['role']}-{len(item['text'])}",
            actual,
            expected,
            [
                {
                    "name": "cosine",
                    "actual": float(cosine),
                    "operator": ">=",
                    "expected": cosine_min,
                    "passed": bool(cosine >= cosine_min),
                },
                {
                    "name": "values_outside_tolerance",
                    "actual": mismatch,
                    "operator": "==",
                    "expected": 0,
                    "passed": mismatch == 0,
                },
            ],
        )
        roles.setdefault(item["role"], actual)
        print(
            f"Jina role={item['role']}, cosine={cosine:.8f}, maxabs={np.max(np.abs(actual - expected)):.6g}"
        )
    # The adapters must affect the embedding even with identical input text.
    with evidence_stage("comparison"):
        assert np.linalg.norm(roles["default"] - roles["query"]) > 0.01
    with evidence_stage("comparison"):
        assert np.linalg.norm(roles["query"] - roles["document"]) > 0.01
