# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Gemma -> DPM-Solver++ -> DC autoencoder pipeline through the native text-to-image Task."""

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
    path.stem: json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}


def selected(config, case_name):
    manifest = CASES[case_name][0]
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


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_SANA_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    (manifest,) = {(item["hf_id"], item["hf_revision"]) for item in MANIFESTS.values()}
    return Path(snapshot_download(manifest[0], revision=manifest[1], local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            path = tmp_path_factory.mktemp("sana") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=path,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = path
        return built[manifest["name"]]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import SanaPipeline

    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = SanaPipeline.from_pretrained(
        checkpoint, local_files_only=True, variant="bf16", torch_dtype=torch.float32
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    manifest, case = CASES[case_name]
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    noise = np.random.default_rng(case["seed"]).standard_normal((1, 32, 32, 32)).astype(np.float32)
    raw = tmp_path / "latents.f32"
    raw.write_bytes(noise.tobytes())
    destination = tmp_path / "native.png"
    with evidence_stage("native"):
        subprocess.run(
            [
                os.environ["TRTMC_BINARY"],
                "generate-image",
                str(target),
                "--runtime-root",
                os.environ["TRTMC_RUNTIME_ROOT"],
                "--task",
                manifest["task"],
                "--prompt",
                case["prompt"],
                "--num-steps",
                str(case["num_steps"]),
                "--guidance-scale",
                str(case["guidance_scale"]),
                "--initial-latents-raw",
                str(raw),
                "--output",
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    from PIL import Image
    import torch

    actual = np.asarray(Image.open(destination).convert("RGB"), dtype=np.float32) / 255
    with evidence_stage("reference"):
        pipeline = request.getfixturevalue("reference")
        expected = pipeline(
            case["prompt"],
            num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"],
            eta=0.0,
            latents=torch.from_numpy(noise).cuda(),
            output_type="np",
        ).images[0]
    record_evidence("native", {"pixels": str(destination)})
    record_evidence("reference", {"pixels": expected})
    min_psnr = case.get("min_psnr_db", 40.0)
    max_error = case.get("max_mean_absolute_error", 0.003)
    record_evidence("thresholds", {"psnr": min_psnr, "mean_absolute_error": max_error})
    with evidence_stage("compare"):
        assert actual.shape == expected.shape == (1024, 1024, 3)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        delta = actual.astype(np.float64) - expected.astype(np.float64)
        mse = np.square(delta).mean()
        psnr = float(-10 * np.log10(max(mse, 1e-20)))
        mae = float(np.abs(delta).mean())
        record_evidence("metrics", {"psnr": psnr, "mean_absolute_error": mae})
        measured = f"PSNR={psnr:.3f} dB, mean absolute error={mae:.6f}"
        assert psnr >= min_psnr, f"Sana image {measured}"
        assert mae <= max_error, f"Sana image {measured}"
