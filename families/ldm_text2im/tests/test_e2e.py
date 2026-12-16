# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned BERT -> DDIM -> VAE pipeline through the native text-to-image Task."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/ldm-text2im-large-256-fp32.json").read_text())


def selected(config, case):
    models = {
        value.strip()
        for raw in config.getoption("--e2e-model") or []
        for value in raw.split(",")
        if value.strip()
    }
    cases = {
        value.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for value in raw.split(",")
        if value.strip()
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
    return (
        (not models or bool(models & {MANIFEST["family"], MANIFEST["name"], case["name"]}))
        and (not cases or case["name"] in cases)
    )

@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_LDM_TEXT2IM_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    path = tmp_path_factory.mktemp("ldm") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=path, family=MANIFEST["family"],
                           task=MANIFEST["task"], precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return path


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import LDMTextToImagePipeline

    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = LDMTextToImagePipeline.from_pretrained(checkpoint, local_files_only=True,
                                                     torch_dtype=torch.float32).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": MANIFEST["hf_id"],
                                   "hf_revision": MANIFEST["hf_revision"]})
    noise = np.random.default_rng(case["seed"]).standard_normal((1, 4, 32, 32)).astype(np.float32)
    raw = tmp_path / "latents.f32"
    raw.write_bytes(noise.tobytes())
    destination = tmp_path / "native.png"
    with evidence_stage("native"):
        subprocess.run([os.environ["TRTMC_BINARY"], "generate-image", str(target),
            "--runtime-root", os.environ["TRTMC_RUNTIME_ROOT"], "--task", MANIFEST["task"],
            "--prompt", case["prompt"], "--num-steps", str(case["num_steps"]),
            "--guidance-scale", str(case["guidance_scale"]), "--initial-latents-raw", str(raw),
            "--output", str(destination)], check=True, capture_output=True, text=True, timeout=300)
    from PIL import Image
    import torch

    actual = np.asarray(Image.open(destination).convert("RGB"), dtype=np.float32) / 255
    with evidence_stage("reference"):
        pipeline = request.getfixturevalue("reference")
        expected = pipeline(case["prompt"], num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"], eta=0.0, latents=torch.from_numpy(noise).cuda(),
            output_type="np").images[0]
    record_evidence("native", {"pixels": str(destination)})
    record_evidence("reference", {"shape": list(expected.shape)})
    record_evidence("thresholds", {"psnr": 40.0, "mean_absolute_error": 0.003})
    with evidence_stage("compare"):
        assert actual.shape == expected.shape == (256, 256, 3)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        delta = actual.astype(np.float64) - expected.astype(np.float64)
        mse = np.square(delta).mean()
        psnr = float(-10 * np.log10(max(mse, 1e-20)))
        mae = float(np.abs(delta).mean())
        assert psnr >= 40.0, f"LDM image PSNR={psnr:.3f} dB"
        assert mae <= 0.003, f"LDM image mean absolute error={mae:.6f}"
