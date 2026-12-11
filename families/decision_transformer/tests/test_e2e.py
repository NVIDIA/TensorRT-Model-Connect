# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""All three prediction heads through the public SDK against the pinned model."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/decision-transformer-hopper-fp32.json").read_text())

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
    explicit = os.environ.get("TRTMC_DECISION_TRANSFORMER_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("trajectory") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=target,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["context_length"],
            )
        )
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import DecisionTransformerModel
    torch.set_float32_matmul_precision("highest")
    return DecisionTransformerModel.from_pretrained(checkpoint, local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="eager").cuda().eval()


def invoke(bundle, data, tmp_path, *, check=True):
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    consumer = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_decision_transformer_sdk_cpp"
    result = subprocess.run([str(consumer), str(bundle), os.environ["TRTMC_RUNTIME_ROOT"],
        str(source), str(destination)], capture_output=True, text=True, check=check, timeout=120)
    return json.loads(destination.read_text()) if check else result


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    case = CASES[case_name]
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    model = request.getfixturevalue("reference")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": MANIFEST["hf_id"],
        "hf_revision": MANIFEST["hf_revision"]})
    rng = np.random.default_rng(case["seed"])
    length, context = case["length"], MANIFEST["context_length"]
    states = rng.standard_normal((1, length, 11)).astype(np.float32)
    actions = rng.uniform(-1, 1, (1, length, 3)).astype(np.float32)
    returns = rng.uniform(0, 5, (1, length, 1)).astype(np.float32)
    times = np.arange(case["start_timestep"], case["start_timestep"] + length, dtype=np.int64)[None]
    mask = np.asarray(case["mask"] or [1] * length, dtype=np.int64)[None]
    data = {"states": states.ravel().tolist(), "actions": actions.ravel().tolist(),
        "returns_to_go": returns.ravel().tolist(), "timesteps": times.ravel().tolist(),
        "attention_mask": case["mask"], "state_dim": 11, "action_dim": 3}
    with evidence_stage("native"):
        actual = invoke(target, data, tmp_path)
    import torch
    def padded(array):
        shape = (1, context - length, *array.shape[2:])
        return torch.from_numpy(np.concatenate([np.zeros(shape, dtype=array.dtype), array], axis=1)).cuda()
    with evidence_stage("reference"), torch.inference_mode():
        expected = model(states=padded(states), actions=padded(actions), returns_to_go=padded(returns),
            timesteps=padded(times), attention_mask=padded(mask), return_dict=False)
    record_evidence("thresholds", {"absolute_error": 0.0005})
    with evidence_stage("compare"):
        for key, prediction, columns in zip(("states", "actions", "returns_to_go"), expected, (11, 3, 1)):
            observed = np.asarray(actual[key]["values"], dtype=np.float32).reshape(length, columns)
            wanted = prediction[0, -length:].float().cpu().numpy()
            assert actual[key]["rows"] == length and actual[key]["columns"] == columns
            assert np.isfinite(observed).all() and np.isfinite(wanted).all()
            np.testing.assert_allclose(observed, wanted, atol=0.0005, rtol=0)
    record_evidence("native", actual)
    record_evidence("reference", {"heads": [list(value.shape) for value in expected]})
    # The public SDK must reject invalid requests before executing an engine.
    invalid = dict(data, timesteps=[1000] * length)
    rejected = invoke(target, invalid, tmp_path, check=False)
    assert rejected.returncode != 0 and "timestep is outside its embedding table" in rejected.stderr
    invalid = dict(data, attention_mask=[0] * length)
    rejected = invoke(target, invalid, tmp_path, check=False)
    assert rejected.returncode != 0 and "requires an unmasked trajectory row" in rejected.stderr
    invalid = dict(data, states=[1e39] + data["states"][1:])
    rejected = invoke(target, invalid, tmp_path, check=False)
    assert rejected.returncode != 0 and "inputs must be finite" in rejected.stderr
    invalid = {"states": [0] * (21 * 11), "actions": [0] * (21 * 3),
        "returns_to_go": [0] * 21, "timesteps": list(range(21)), "attention_mask": [],
        "state_dim": 11, "action_dim": 3}
    rejected = invoke(target, invalid, tmp_path, check=False)
    assert rejected.returncode != 0 and "dimensions do not match" in rejected.stderr
