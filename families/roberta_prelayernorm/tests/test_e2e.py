# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native Task -> full masked-vocabulary logits."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/efficient-mlm-m040-fp32.json").read_text())

CASES = {case["name"]: case for case in MANIFEST["testcases"]}

def selected(config, case_name):
    models = {
        name.strip()
        for raw in config.getoption("--e2e-model") or []
        for name in raw.split(",")
        if name.strip()
    }
    cases = {
        name.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for name in raw.split(",")
        if name.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not models and not cases:
        return os.environ.get("TRTMC_E2E") == "1"
    return (not models or bool(models & {MANIFEST["family"], MANIFEST["name"]})) and (
        not cases or case_name in cases
    )


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_ROBERTA_PRELAYERNORM_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("prelayernorm") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=target, family=MANIFEST["family"],
              task=MANIFEST["task"], precision=MANIFEST["precision"],
              max_sequence_length=MANIFEST["max_sequence_length"],
              tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    case = CASES[case_name]
    checkpoint = request.getfixturevalue("checkpoint")
    bundle = request.getfixturevalue("bundle")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(checkpoint), "hf_id": MANIFEST["hf_id"],
                                   "hf_revision": MANIFEST["hf_revision"]})
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file()
    assert (runtime / "libtrtmc_model_roberta_prelayernorm.so").is_file()
    with evidence_stage("native"):
        completed = subprocess.run([str(binary), "encode", str(bundle), "--runtime-root", str(runtime),
             "--task", MANIFEST["task"], "--text", case["prompt"]], check=True,
             capture_output=True, text=True, timeout=120)
        actual = json.loads(completed.stdout)
    record_evidence("native", actual)
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    with evidence_stage("reference"):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        inputs = tokenizer(case["prompt"], return_tensors="pt")
        reference = AutoModelForMaskedLM.from_pretrained(checkpoint, local_files_only=True,
                                                        dtype=torch.float32).eval()
        with torch.inference_mode():
            logits = reference(**inputs).logits[0].numpy()
    indices = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero().flatten().tolist()
    expected = logits[indices]
    positions = actual["positions"]
    assert [token["token_index"] for token in positions] == indices
    assert actual["shape"] == list(expected.shape)
    assert actual["score_kind"] == "logit"
    declared = json.loads((checkpoint / "config.json").read_text()).get("vocabulary_id")
    expected_id = declared if declared is not None else f"{MANIFEST['hf_id']}@{MANIFEST['hf_revision']}"
    assert actual["vocabulary_id"] == expected_id
    native = np.asarray(actual["logits"]).reshape(expected.shape)
    record_evidence("reference", {"values": expected.tolist(), "positions": indices})
    record_evidence("thresholds", {"max_abs": 0.005, "cosine": 0.99999})
    with evidence_stage("compare"):
        assert np.isfinite(native).all()
        np.testing.assert_allclose(native, expected, rtol=0, atol=0.005)
        cosine = np.dot(native.ravel(), expected.ravel()) / (
            np.linalg.norm(native) * np.linalg.norm(expected))
        assert cosine >= 0.99999
