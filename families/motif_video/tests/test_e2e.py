# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text-conditioned video oracle, including initialization and replay."""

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
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# The FP32 build matches the FP32 Diffusers pipeline closely; other builds read
# their limits from thresholds/<case>.json.
FP32_THRESHOLDS = {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}


def thresholds(manifest, case):
    if manifest["precision"] == "fp32":
        return FP32_THRESHOLDS
    path = ROOT / "thresholds" / f"{case['name']}.json"
    assert path.is_file(), f"selected motif_video E2E requires exact thresholds: {path}"
    return json.loads(path.read_text())["threshold_overrides"]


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
    for _ in range(16 * 3 * 32 * 32):
        u, v = uniform(), uniform()
        values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
    return np.asarray(values, dtype=np.float32).reshape(1, 16, 3, 32, 32)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_MOTIF_VIDEO_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    (revision,) = {manifest["hf_revision"] for manifest in MANIFESTS}
    (hf_id,) = {manifest["hf_id"] for manifest in MANIFESTS}
    return Path(snapshot_download(hf_id, revision=revision, local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("motif_video") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import MotifVideoPipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = MotifVideoPipeline.from_pretrained(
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
    limits = thresholds(manifest, case)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    noise = initial_noise(case["seed"])
    data = {key: case[key] for key in ("prompt", "seed", "num_steps")}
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
                    / "test_motif_video_sdk_cpp"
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
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(9, 256, 256, 3)
        metadata = json.loads(destination.read_text())
    import torch

    with evidence_stage("reference"), torch.inference_mode():
        pipeline.to("cuda")
        try:
            expected = pipeline(
                case["prompt"],
                height=256,
                width=256,
                num_inference_steps=case["num_steps"],
                latents=torch.from_numpy(noise).cuda(),
                num_frames=9,
                negative_prompt="",
                max_sequence_length=512,
                output_type="np",
            ).frames[0]
        finally:
            # Keep the checkpoint in host memory between cases so the native
            # consumer can load all three engines independently on this GPU.
            pipeline.to("cpu")
            torch.cuda.empty_cache()
    record_evidence("thresholds", limits)
    with evidence_stage("compare"):
        assert metadata == {"height": 256, "width": 256, "channels": 3, "frames": 9}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        error = actual.astype(np.float64) - expected.astype(np.float64)
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        record_evidence(
            "reference",
            {
                "shape": list(expected.shape),
                "absolute_pixel_error": float(np.abs(error).max()),
                "mean_absolute_error": float(np.abs(error).mean()),
                "psnr_db": float(psnr),
            },
        )
        np.testing.assert_allclose(actual, expected, atol=limits["absolute_pixel_error"], rtol=0)
        assert np.abs(error).mean() <= limits["mean_absolute_error"]
        assert psnr >= limits["psnr_db"]
    record_evidence("native", {"pixels": str(destination) + ".f32"})
