# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native SqueezeBERT features with the pinned Transformers reference."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "squeezebert"
HERE = Path(__file__).resolve().parent
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((HERE / "manifests").glob("*.json"))
}


def _filter(raw):
    return {part.strip() for value in raw or [] for part in value.split(",") if part.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _filter(metafunc.config.getoption("--e2e-model"))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line
            for raw in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    cases = _filter(metafunc.config.getoption("--e2e-testcase"))
    selected = [
        name
        for name in MANIFESTS
        if (not models or FAMILY in models or name in models) and (not cases or name in cases)
    ]
    named_family = FAMILY in models or bool(models.intersection(MANIFESTS))
    if named_family and not selected:
        raise pytest.UsageError("SqueezeBERT E2E selectors matched no case")
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="E2E requires an explicit selector"))
            for name in selected
        ]
    metafunc.parametrize("case_name", selected)


@pytest.fixture
def selected_case(request):
    # Empty parameter lists are skipped by pytest, so validate the session's
    # cross-family selection before an empty SqueezeBERT case can be ignored.
    cases = _filter(request.config.getoption("--e2e-testcase"))
    if (
        not cases
        or request.config.getoption("--e2e-model")
        or request.config.getoption("--e2e-models-file")
    ):
        return
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec") and item.originalname and "e2e" in item.originalname
    }
    if not collected.intersection(cases):
        pytest.fail("E2E selectors matched no collected testcase")


@pytest.mark.e2e
def test_selected_e2e_case(selected_case):
    pass


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _run_json(binary, root, bundle, task, *arguments):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(root), env.get("LD_LIBRARY_PATH"))))
    completed = subprocess.run(
        [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(root),
            "--task",
            task,
            *arguments,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    return json.loads(next(line for line in completed.stdout.splitlines() if line.startswith("{")))


def _reference(model_dir: Path, text: str, length: int, kind: str):
    import torch
    from transformers import BertTokenizerFast, SqueezeBertModel

    tokenizer = BertTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"))
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=length)
    model, info = SqueezeBertModel.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=False,
        dtype=torch.float32,
        output_loading_info=True,
    )
    assert not info["missing_keys"], info
    assert not info["mismatched_keys"], info
    with torch.inference_mode():
        output = model.eval()(**encoded)
    features = output.last_hidden_state[0] if kind == "token" else output.pooler_output[0]
    return encoded.input_ids[0].tolist(), features.numpy()


def _compare(native, reference, tmp_path):
    assert native.shape == reference.shape
    assert native.size > 0 and np.isfinite(native).all() and np.isfinite(reference).all()
    native_file, reference_file = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_file, native)
    np.save(reference_file, reference)
    native_flat = native.astype(np.float64).ravel()
    ref_flat = reference.astype(np.float64).ravel()
    cosine = float(
        native_flat @ ref_flat / (np.linalg.norm(native_flat) * np.linalg.norm(ref_flat))
    )
    error = float(np.max(np.abs(native - reference)))
    # B300A, TensorRT 11.4: two healthy builds per task stayed below 8.4e-7.
    # Eight negative runs (missing mask, missing scale, epsilon 1e-3, shifted
    # query groups, each tested on both tasks) had max error of at least 2.15e-3.
    maximum_error = 0.001
    bounds = (
        ("cosine", "Cosine similarity", cosine, ">=", 0.99999, cosine >= 0.99999),
        (
            "maxabs",
            "Maximum absolute feature error",
            error,
            "<=",
            maximum_error,
            error <= maximum_error,
        ),
    )
    checks = [
        {
            "name": name,
            "label": label,
            "scope": "independent_reference",
            "actual": actual,
            "operator": operator,
            "expected": expected,
            "passed": passed,
        }
        for name, label, actual, operator, expected, passed in bounds
    ]
    record_evidence("native", {"features": native, "file": native_file})
    record_evidence("reference", {"features": reference, "file": reference_file})
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers SqueezeBertModel",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": checks,
        },
    )
    assert all(item["passed"] for item in checks), checks


@pytest.mark.e2e
@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download

    manifest = MANIFESTS[case_name]
    (case,) = manifest["testcases"]
    model_dir = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    source = HERE / "data" / case["input_text_file"]
    text = source.read_text(encoding="utf-8")
    record_evidence("inputs", {"text": text, "source_file": source.name})
    task = manifest["task"]
    length = manifest["max_sequence_length"]
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=task,
            precision=manifest["precision"],
            max_sequence_length=length,
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    payload = _run_json(binary, root, bundle, task, "--text", text)
    kind = "token" if task == "text_to_token_features" else "pooled"
    reference_ids, reference = _reference(model_dir, text, length, kind)
    assert payload["feature_kind"] == kind
    if kind == "token":
        assert payload["axes"] == ["token", "feature"]
        assert payload["shape"] == list(reference.shape)
        assert [token["token_id"] for token in payload["tokens"]] == reference_ids
        assert [token["token_index"] for token in payload["tokens"]] == list(
            range(len(reference_ids))
        )
        assert [token["input_index"] for token in payload["tokens"]] == (
            [-1] + [0] * (len(reference_ids) - 2) + [-1]
        )
    else:
        assert payload["pooling"] == "cls" and payload["normalization"] == "none"
    assert payload["dim"] == reference.shape[-1]
    native = np.asarray(payload["values"], dtype=np.float32).reshape(reference.shape)
    token_ids = _run_json(binary, root, bundle, task, "--token-ids", json.dumps(reference_ids))
    assert token_ids["values"] == payload["values"]
    _compare(native, reference, tmp_path)
