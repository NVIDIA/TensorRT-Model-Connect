# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned GatorTron-Base parity through the public native token-feature Task."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

MANIFEST = json.loads(
    Path(__file__)
    .with_name("manifests")
    .joinpath("gatortron-base.json")
    .read_text(encoding="utf-8")
)
CASE = MANIFEST["testcases"][0]
UNMATCHED_CASE = "unmatched-megatron-bert-testcase"
COSINE_MIN = 0.99999
MAX_RELATIVE_L2 = 0.001


def pytest_generate_tests(metafunc):
    """Select the one pinned case through the repository E2E selectors."""
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    cases = {item.strip() for arg in config.getoption("--e2e-testcase") for item in arg.split(",")}
    models = {item.strip() for arg in config.getoption("--e2e-model") for item in arg.split(",")}
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    name = CASE["name"]
    selected = (not cases or name in cases) and (
        not models or bool({name, MANIFEST["family"]} & models)
    )
    if not selected and models & {name, MANIFEST["family"]}:
        raise pytest.UsageError(f"Megatron-BERT selection must include testcase {name}")
    if not models and cases and not selected:
        params = [pytest.param(UNMATCHED_CASE, id=UNMATCHED_CASE)]
    elif not cases and not models:
        params = [pytest.param(name, id=name, marks=pytest.mark.skip(reason="Select the E2E case"))]
    else:
        params = [pytest.param(name, id=name)] if selected else []
    metafunc.parametrize("case_name", params)


def _require_case_collected(request):
    filters = {
        item.strip()
        for arg in request.config.getoption("--e2e-testcase")
        for item in arg.split(",")
    }
    collected = {
        item.callspec.id
        for item in request.session.items
        if (getattr(item, "originalname", "") or "").endswith("e2e") and hasattr(item, "callspec")
    }
    if not filters & collected:
        pytest.fail(f"No collected E2E testcase matches {sorted(filters)}")
    pytest.skip("Megatron-BERT is outside the selected E2E testcases")


def _reference(model_dir, request_file):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    encoded = tokenizer(
        request_file.read_text(encoding="utf-8"),
        return_tensors="pt",
        truncation=True,
        max_length=MANIFEST["max_sequence_length"],
        return_special_tokens_mask=True,
    )
    special = encoded.pop("special_tokens_mask")[0].tolist()
    model, loading = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        dtype={"fp32": torch.float32}[CASE["reference_precision"]],
        output_loading_info=True,
        add_pooling_layer=False,
    )
    assert not loading["missing_keys"], loading
    assert not loading["mismatched_keys"], loading
    model.eval()
    # Run the independent reference on CPU and keep the single GPU for TensorRT.
    with torch.inference_mode():
        features = model(**encoded).last_hidden_state[0].numpy()
    ids = encoded["input_ids"][0].tolist()
    token_map = [[token_id, i, -1 if special[i] else 0] for i, token_id in enumerate(ids)]
    return token_map, features


def _run_sdk(bundle, request, root):
    executables = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    program = executables / "test_megatron_bert_sdk_cpp"
    command = [str(program), str(bundle), str(root), str(request)]
    record_evidence("commands", {"argv": command})
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
    native = json.loads(result.stdout)
    c_program = executables / "test_megatron_bert_sdk_c"
    subprocess.run(
        [str(c_program), str(bundle), str(root), request.read_text(encoding="utf-8")],
        check=True,
        timeout=300,
    )
    return native["token_map"], np.asarray(native["values"], dtype=np.float32).reshape(
        native["shape"]
    )


def _compare(native, reference, tmp_path):
    native_tokens, actual = native
    reference_tokens, expected = reference
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    assert actual.shape[0] == len(native_tokens) == len(reference_tokens)
    a = actual.astype(np.float64)
    b = expected.astype(np.float64)
    norm = np.linalg.norm(b, axis=1)
    assert np.all(norm > 0) and np.all(np.linalg.norm(a, axis=1) > 0)
    cosine = float(np.min(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * norm)))
    relative_l2 = float(np.max(np.linalg.norm(a - b, axis=1) / norm))
    native_file, reference_file = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_file, actual)
    np.save(reference_file, expected)
    record_evidence("native", {"features": native_file, "token_ids": [t[0] for t in native_tokens]})
    record_evidence(
        "reference", {"features": reference_file, "reference_ids": [t[0] for t in reference_tokens]}
    )
    scope = "independent_reference"
    checks = [
        {
            "name": "token_map",
            "label": "Token IDs, order and special framing",
            "scope": scope,
            "actual": int(native_tokens == reference_tokens),
            "operator": "==",
            "expected": 1,
            "passed": native_tokens == reference_tokens,
        },
        {
            "name": "min_cosine",
            "label": "Minimum per-token cosine",
            "scope": scope,
            "actual": cosine,
            "operator": ">=",
            "expected": COSINE_MIN,
            "passed": cosine >= COSINE_MIN,
        },
        {
            "name": "max_relative_l2",
            "label": "Maximum per-token relative L2",
            "scope": scope,
            "actual": relative_l2,
            "operator": "<=",
            "expected": MAX_RELATIVE_L2,
            "passed": relative_l2 <= MAX_RELATIVE_L2,
        },
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "GatorTron-Base token features",
            "scope": scope,
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": checks,
        },
    )
    assert native_tokens == reference_tokens
    assert cosine >= COSINE_MIN
    assert relative_l2 <= MAX_RELATIVE_L2


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name, tmp_path, request):
    """Build and run the exact checkpoint and compare every emitted token with AutoModel."""
    from huggingface_hub import snapshot_download

    if case_name == UNMATCHED_CASE:
        _require_case_collected(request)
    assert case_name == CASE["name"]
    model_dir = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    text_file = tmp_path / "gatortron-base-input.txt"
    text_file.write_text(CASE["prompt"], encoding="utf-8")
    record_evidence(
        "inputs",
        {
            "prompt": text_file.read_text(encoding="utf-8"),
            "input_file": text_file,
            "manifest": MANIFEST,
            "case": CASE,
        },
    )
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        actual = _run_sdk(bundle, text_file, Path(os.environ["TRTMC_RUNTIME_ROOT"]))
    with evidence_stage("reference"):
        expected = _reference(model_dir, text_file)
    with evidence_stage("compare"):
        _compare(actual, expected, tmp_path)
