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
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
# FP32 bounds; an fp16 or FP8 case states its own in the manifest.
DEFAULT_MAX_ABS = 0.005
DEFAULT_MIN_COSINE = 0.99999


def selected(config, manifest, case_name):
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
    return (not models or bool(models & {manifest["family"], manifest["name"]})) and (
        not cases or case_name in cases
    )


def checkpoint(manifest):
    explicit = os.environ.get("TRTMC_ROBERTA_PRELAYERNORM_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    built = {}

    def get(manifest, model_dir):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("prelayernorm") / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(model_dir=model_dir, output_path=target,
                      family=manifest["family"], task=manifest["task"],
                      precision=manifest["precision"],
                      quantization=manifest.get("quantization"),
                      max_sequence_length=manifest["max_sequence_length"],
                      tensor_parallel_size=manifest["tensor_parallel_size"]))
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return get


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config, manifest, case_name):
        pytest.skip("real E2E requires an explicit selection")
    model_dir = checkpoint(manifest)
    bundle = request.getfixturevalue("bundles")(manifest, model_dir)
    checkpoint_dir = model_dir
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(checkpoint_dir), "hf_id": manifest["hf_id"],
                                   "hf_revision": manifest["hf_revision"]})
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file()
    assert (runtime / "libtrtmc_model_roberta_prelayernorm.so").is_file()
    with evidence_stage("native"):
        completed = subprocess.run([str(binary), "encode", str(bundle), "--runtime-root", str(runtime),
             "--task", manifest["task"], "--text", case["prompt"]], check=True,
             capture_output=True, text=True, timeout=120)
        actual = json.loads(completed.stdout)
    record_evidence("native", actual)
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    with evidence_stage("reference"):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
        inputs = tokenizer(case["prompt"], return_tensors="pt")
        reference = AutoModelForMaskedLM.from_pretrained(checkpoint_dir, local_files_only=True,
                                                        dtype=torch.float32).eval()
        with torch.inference_mode():
            logits = reference(**inputs).logits[0].numpy()
    indices = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero().flatten().tolist()
    expected = logits[indices]
    positions = actual["positions"]
    assert [token["token_index"] for token in positions] == indices
    assert actual["shape"] == list(expected.shape)
    assert actual["score_kind"] == "logit"
    declared = json.loads((checkpoint_dir / "config.json").read_text()).get("vocabulary_id")
    expected_id = declared if declared is not None else f"{manifest['hf_id']}@{manifest['hf_revision']}"
    assert actual["vocabulary_id"] == expected_id
    native = np.asarray(actual["logits"]).reshape(expected.shape)
    record_evidence("reference", {"values": expected.tolist(), "positions": indices})
    max_abs = float(case.get("max_abs", DEFAULT_MAX_ABS))
    min_cosine = float(case.get("min_cosine", DEFAULT_MIN_COSINE))
    record_evidence("thresholds", {"max_abs": max_abs, "cosine": min_cosine})
    with evidence_stage("compare"):
        assert np.isfinite(native).all()
        np.testing.assert_allclose(native, expected, rtol=0, atol=max_abs)
        cosine = np.dot(native.ravel(), expected.ravel()) / (
            np.linalg.norm(native) * np.linalg.norm(expected))
        assert cosine >= min_cosine
        if "expected_top1" in case:
            # The checkpoint's own answer: the engine must rank the same token first.
            words = [tokenizer.decode([token]).strip() for token in native.argmax(axis=-1)]
            assert words == case["expected_top1"]
            assert words == [tokenizer.decode([t]).strip() for t in expected.argmax(axis=-1)]
