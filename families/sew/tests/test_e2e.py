# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""All frame features and timing metadata through the public audio Task."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/sew-tiny-100k-fp32.json").read_text())


def selected(config, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(line.strip() for line in Path(models_file).read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {MANIFEST["family"], MANIFEST["name"], case["name"]})


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_SEW_MODEL_DIR")
    from huggingface_hub import snapshot_download

    pinned = Path(
        snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True)
    )
    if explicit and Path(explicit).resolve() != pinned.resolve():
        raise ValueError("checkpoint override must resolve to the pinned Hugging Face snapshot")
    return pinned


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("sew") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=target, family=MANIFEST["family"],
            task=MANIFEST["task"], precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import SEWModel, Wav2Vec2FeatureExtractor
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = SEWModel.from_pretrained(checkpoint, local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="eager").cuda().eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    return model, processor


def invoke(target, data, tmp_path, *, check=True):
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_sew_sdk_cpp"), str(target), str(runtime), str(source), str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, check=check, timeout=120)
    return (json.loads(destination.read_text()), np.fromfile(str(destination) + ".f32", dtype=np.float32)) if check else result


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    model, processor = request.getfixturevalue("reference")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": MANIFEST["hf_id"],
        "hf_revision": MANIFEST["hf_revision"]})
    time = np.arange(16000, dtype=np.float64) / 16000
    noise = np.random.default_rng(case["seed"]).standard_normal(16000) * 0.01
    if case["signal"] == "chirp":
        samples = 0.2 * np.sin(2 * np.pi * (220 * time + 340 * time**2)) + noise
    else:
        assert case["signal"] == "tones"
        samples = 0.1 * np.sin(2 * np.pi * 440 * time) + 0.12 * np.sin(2 * np.pi * 880 * time) + noise + 0.05
    samples = samples.astype(np.float32)
    data = {"samples": samples.tolist()}
    if not case["omit_sample_rate"]:
        data["sample_rate"] = 16000
    with evidence_stage("native"):
        metadata, actual = invoke(target, data, tmp_path)
        actual = actual.reshape(metadata["rows"], metadata["columns"])
    import torch
    with evidence_stage("reference"), torch.inference_mode():
        expected = model(**processor(samples, sampling_rate=16000, return_tensors="pt").to("cuda"))
        expected = expected.last_hidden_state[0].float().cpu().numpy()
    record_evidence("thresholds", {"absolute_error": 0.001, "cosine_similarity": 0.99999})
    with evidence_stage("compare"):
        assert actual.shape == expected.shape == (49, 512)
        assert metadata == {"rows": 49, "columns": 512, "sample_rate": 16000,
            "frame_stride_samples": 320, "first_frame_center_samples": 199.5}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, atol=0.001, rtol=0)
        cosine = np.dot(actual.ravel(), expected.ravel()) / (np.linalg.norm(actual) * np.linalg.norm(expected))
        assert cosine >= 0.99999
    record_evidence("native", {"features": str(tmp_path / "output.json.f32"), "metadata": metadata})
    record_evidence("reference", {"shape": list(expected.shape)})
    for invalid in (dict(data, channels=2), dict(data, sample_rate=8000), dict(data, samples=data["samples"][:-1])):
        rejected = invoke(target, invalid, tmp_path, check=False)
        assert rejected.returncode != 0 and "exactly 16000 mono samples" in rejected.stderr
