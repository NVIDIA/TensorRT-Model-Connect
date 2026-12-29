# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text-conditioned image oracle (bf16 and fp32 builds), including initialization and replay."""

import json
import math
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
# The fp32 manifest names the checkpoint; every manifest pins the same one.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "ovis-image-7b-fp32")
assert all(
    (m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    for m in MANIFESTS
)
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Bounds of the fp32 build against the Diffusers fp32 pipeline; reduced-precision cases
# carry their own in the manifest.
BOUNDS = {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}


def selected(config, manifest, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {manifest["family"], manifest["name"], case["name"]}
    )


def initial_noise(seed):
    # Portable family seed contract: SplitMix64 uniforms, scalar Box-Muller.
    mask = (1 << 64) - 1

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        value = seed
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        return ((value >> 11) + 0.5) * 2**-53

    values = []
    for _ in range(16 * 64 * 64):
        u, v = uniform(), uniform()
        values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
    return np.asarray(values, dtype=np.float32).reshape(1, 16, 64, 64)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_OVIS_IMAGE_MODEL_DIR")
    from huggingface_hub import snapshot_download

    pinned = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    if explicit and Path(explicit).resolve() != pinned.resolve():
        raise ValueError("checkpoint override must resolve to the pinned Hugging Face snapshot")
    return pinned


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def bundle(manifest):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("ovis_image") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                        quantization=manifest.get("quantization"),
                    )
                )
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import OvisImagePipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = OvisImagePipeline.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.float32
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    pipeline = request.getfixturevalue("reference")
    bounds = {key: case.get(key, value) for key, value in BOUNDS.items()}
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    noise = initial_noise(case["seed"])
    data = {key: case[key] for key in ("prompt", "seed", "num_steps", "guidance_scale")}
    if case["replay"]:
        data["initial_latents"] = noise.reshape(-1).tolist()
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(
                    Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
                    / "test_ovis_image_sdk_cpp"
                ),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(512, 512, 3)
        metadata = json.loads(destination.read_text())
    import torch

    with evidence_stage("reference"), torch.inference_mode():
        pipeline.to("cuda")
        try:
            expected = pipeline(
                case["prompt"],
                height=512,
                width=512,
                num_inference_steps=case["num_steps"],
                guidance_scale=case["guidance_scale"],
                latents=pipeline._pack_latents(torch.from_numpy(noise).cuda(), 1, 16, 64, 64),
                max_sequence_length=256,
                output_type="np",
            ).images[0]
        finally:
            # Keep the checkpoint in host memory between cases so the native
            # consumer can load all three engines independently on this GPU.
            pipeline.to("cpu")
            torch.cuda.empty_cache()
    record_evidence("thresholds", bounds)
    with evidence_stage("compare"):
        assert metadata == {"height": 512, "width": 512, "channels": 3}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        error = actual.astype(np.float64) - expected.astype(np.float64)
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        print(
            f"{case_name}: largest pixel error {np.abs(error).max():.4g}, "
            f"mean {np.abs(error).mean():.4g}, PSNR {psnr:.2f} dB"
        )
        np.testing.assert_allclose(actual, expected, atol=bounds["absolute_pixel_error"], rtol=0)
        assert np.abs(error).mean() <= bounds["mean_absolute_error"]
        assert psnr >= bounds["psnr_db"]
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape), "psnr_db": float(psnr)})
