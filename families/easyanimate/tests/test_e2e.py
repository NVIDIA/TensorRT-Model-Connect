# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete publisher video oracle, including initialization and replay."""

import json
import math
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence, record_reference_comparison

ROOT = Path(__file__).parent
MANIFESTS = {
    path.stem: json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (name, case)
    for name, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
# FP32 parity bounds; a case may set its own (reduced-precision builds).
THRESHOLDS = {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}


def selected(config, manifest, case):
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
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not models and not cases:
        return os.environ.get("TRTMC_E2E") == "1"
    return (not models or bool(models & {manifest["family"], manifest["name"], case["name"]})) and (
        not cases or case["name"] in cases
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
    explicit = os.environ.get("TRTMC_EASYANIMATE_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    manifest = next(iter(MANIFESTS.values()))
    return Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    """Build each manifest's bundle once, when its first case runs; keep one at a time."""
    built = {}

    def get(name):
        if name not in built:
            for previous in built.values():
                previous.unlink(missing_ok=True)
            built.clear()
            manifest = MANIFESTS[name]
            target = tmp_path_factory.mktemp("easyanimate") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=manifest["family"],
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[name] = target
        return built[name]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from families.easyanimate.tests.reference import load_pipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = load_pipeline(checkpoint)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest_name, case = CASES[case_name]
    manifest = MANIFESTS[manifest_name]
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest_name)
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
    data = {key: case[key] for key in ("prompt", "seed", "num_steps", "guidance_scale")}
    if case["replay"]:
        data["initial_latents"] = noise.reshape(-1).tolist()
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    record_evidence("inputs", {"request": source})
    thresholds = record_evidence(
        "thresholds", {key: case.get(key, value) for key, value in THRESHOLDS.items()}
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        native_proc = subprocess.run(
            [
                str(
                    Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
                    / "test_easyanimate_sdk_cpp"
                ),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=900,
        )
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(9, 256, 256, 3)
        record_evidence("native", actual)
        metadata = json.loads(destination.read_text())
        evidence_metadata = dict(metadata)
        if native_proc.stderr.strip():
            evidence_metadata["sdk_stderr"] = native_proc.stderr.strip()
        record_evidence("native_metadata", evidence_metadata)
    import torch

    # Load the FP32 PyTorch reference only after the native subprocess releases its
    # 3 TensorRT plans so host RAM does not overlap during cold plan loading.
    pipeline = request.getfixturevalue("reference")
    with evidence_stage("reference"), torch.inference_mode():
        pipeline.to("cuda")
        try:
            expected = (
                pipeline(
                    case["prompt"],
                    height=256,
                    width=256,
                    num_inference_steps=case["num_steps"],
                    guidance_scale=case["guidance_scale"],
                    latents=torch.from_numpy(noise).cuda(),
                    video_length=9,
                    negative_prompt="",
                    output_type="np",
                )
                .frames[0]
                .transpose(1, 2, 3, 0)
            )
            record_evidence("reference", expected)
        finally:
            # Keep the checkpoint in host memory between cases so the native
            # consumer can load all three engines independently on this GPU.
            pipeline.to("cpu")
            torch.cuda.empty_cache()
    with evidence_stage("compare"):
        assert metadata == {"height": 256, "width": 256, "channels": 3, "frames": 9}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        pixel_atol = thresholds["absolute_pixel_error"]
        pixels_outside_tolerance = int(
            np.count_nonzero(~np.isclose(actual, expected, atol=pixel_atol, rtol=0))
        )
        error = actual.astype(np.float64) - expected.astype(np.float64)
        mean_absolute_error = float(np.abs(error).mean())
        psnr = float(-10 * np.log10(max(np.square(error).mean(), 1e-30)))
        mae_limit, psnr_limit = thresholds["mean_absolute_error"], thresholds["psnr_db"]
        mae_passed = mean_absolute_error <= mae_limit
        psnr_passed = psnr >= psnr_limit
        record_reference_comparison(
            "EasyAnimate video parity",
            {"shape": list(actual.shape), "first_values": actual.flat[:8].tolist()},
            {"shape": list(expected.shape), "first_values": expected.flat[:8].tolist()},
            [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": operator,
                    "expected": limit,
                    "passed": passed,
                }
                for name, label, value, operator, limit, passed in (
                    (
                        "pixels_outside_tolerance",
                        f"Values outside atol={pixel_atol:g}",
                        pixels_outside_tolerance,
                        "==",
                        0,
                        pixels_outside_tolerance == 0,
                    ),
                    (
                        "mean_absolute_error",
                        "Mean absolute error",
                        mean_absolute_error,
                        "<=",
                        mae_limit,
                        mae_passed,
                    ),
                    ("psnr_db", "PSNR (dB)", psnr, ">=", psnr_limit, psnr_passed),
                )
            ],
        )
        np.testing.assert_allclose(actual, expected, atol=pixel_atol, rtol=0)
        assert mae_passed, f"Mean absolute error {mean_absolute_error:g} exceeds {mae_limit:g}"
        assert psnr_passed, f"PSNR {psnr:g} dB is below {psnr_limit:g} dB"
