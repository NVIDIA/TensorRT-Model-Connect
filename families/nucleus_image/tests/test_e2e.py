# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text-conditioned image oracle, including initialization and replay."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/nucleus-image-fp32.json").read_text())


def selected(config, case):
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
        names & {MANIFEST["family"], MANIFEST["name"], case["name"]}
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
    explicit = os.environ.get("TRTMC_NUCLEUS_IMAGE_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("nucleus_image") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=target,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return target


def run_reference(checkpoint, case_name, output_path):
    import torch
    from diffusers import NucleusMoEImagePipeline

    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = NucleusMoEImagePipeline.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.float32
    )
    pipeline.set_progress_bar_config(disable=True)
    pipeline.enable_model_cpu_offload()
    with torch.inference_mode():
        pixels = pipeline(
            case["prompt"],
            height=512,
            width=512,
            num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"],
            latents=pipeline._pack_latents(
                torch.from_numpy(initial_noise(case["seed"])).cuda(),
                1,
                16,
                64,
                64,
                pipeline.transformer.config.patch_size,
            ),
            max_sequence_length=256,
            output_type="np",
        ).images[0]
    np.save(output_path, pixels, allow_pickle=False)


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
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
                    / "test_nucleus_image_sdk_cpp"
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
    reference_path = tmp_path / "reference.npy"
    with evidence_stage("reference"):
        # Set the workspace before CUDA creates any cuBLAS handles and
        # isolate PyTorch's deterministic settings from the other tests.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "families.nucleus_image.tests.test_e2e",
                str(directory),
                case_name,
                str(reference_path),
            ],
            check=True,
            env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        )
        expected = np.load(reference_path, allow_pickle=False)
    thresholds = {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}
    if case_name == "nucleus-image-cup-replay":
        # Rounding near expert-choice TopK cutoffs can change the guided replay.
        # On B300, a one-ULP FP32 perturbation of the reference latents after
        # the first Euler update changed decoded RGB values by up to 0.1784.
        # Compared with the unperturbed reference, native replay measured a
        # maximum absolute error of 0.2912, an MAE of 0.01184, and 34.52 dB PSNR.
        thresholds = {"absolute_pixel_error": 0.32, "mean_absolute_error": 0.013, "psnr_db": 33.0}
    record_evidence("thresholds", thresholds)
    with evidence_stage("compare"):
        assert metadata == {"height": 512, "width": 512, "channels": 3}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(
            actual, expected, atol=thresholds["absolute_pixel_error"], rtol=0
        )
        error = actual.astype(np.float64) - expected.astype(np.float64)
        assert np.abs(error).mean() <= thresholds["mean_absolute_error"]
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        assert psnr >= thresholds["psnr_db"]
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape), "psnr_db": float(psnr)})


if __name__ == "__main__":
    run_reference(*sys.argv[1:])
