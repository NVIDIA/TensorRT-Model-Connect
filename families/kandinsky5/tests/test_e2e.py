# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text-conditioned image oracle, including initialization and replay."""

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
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
CASES = [(manifest, case) for manifest in MANIFESTS.values() for case in manifest["testcases"]]
# FP32 replays the publisher's FP32 arithmetic; other manifests carry their own limits.
FP32_THRESHOLDS = {"absolute_pixel_error": 0.01, "mean_absolute_error": 0.002, "psnr_db": 40.0}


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
    for _ in range(16 * 128 * 128):
        u, v = uniform(), uniform()
        values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
    return np.asarray(values, dtype=np.float32).reshape(1, 16, 128, 128)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_KANDINSKY5_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    (revision,) = {(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS.values()}
    return Path(snapshot_download(revision[0], revision=revision[1], local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def get(manifest):
        # Build each manifest's bundle once, only when one of its cases is selected.
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("kandinsky5") / manifest["bundle"]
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
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import Kandinsky5T2IPipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = Kandinsky5T2IPipeline.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.float32
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def _native_environment():
    env = os.environ.copy()
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return env

    # PyTorch can load its wheel's cuBLAS ahead of the system toolkit. Keep the
    # same math libraries in the native process for the FP32 replay comparison.
    directories = {}
    for line in maps.read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        library = Path(fields[5])
        if library.is_absolute() and library.name.startswith(("libcublas.so.", "libcublasLt.so.")):
            directories[str(library.parent)] = None
    if directories:
        search_path = list(directories)
        if previous := env.get("LD_LIBRARY_PATH"):
            search_path.append(previous)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(search_path)
    return env


@pytest.mark.parametrize("case_name", [case["name"] for _, case in CASES])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = next(item for item in CASES if item[1]["name"] == case_name)
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    pipeline = request.getfixturevalue("reference")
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
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(
                    Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
                    / "test_kandinsky5_sdk_cpp"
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
            env=_native_environment(),
        )
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(1024, 1024, 3)
        metadata = json.loads(destination.read_text())
    import torch

    with evidence_stage("reference"), torch.inference_mode():
        pipeline.to("cuda")
        try:
            expected = pipeline(
                case["prompt"],
                height=1024,
                width=1024,
                num_inference_steps=case["num_steps"],
                guidance_scale=case["guidance_scale"],
                latents=torch.from_numpy(noise).cuda().permute(0, 2, 3, 1).unsqueeze(1),
                max_sequence_length=512,
                output_type="np",
            ).image[0]
        finally:
            # Keep the checkpoint in host memory between cases so the native
            # consumer can load all four engines independently on this GPU.
            pipeline.to("cpu")
            torch.cuda.empty_cache()
    limits = manifest.get("thresholds", FP32_THRESHOLDS)
    record_evidence("thresholds", limits)
    with evidence_stage("compare"):
        assert metadata == {"height": 1024, "width": 1024, "channels": 3}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        error = actual.astype(np.float64) - expected.astype(np.float64)
        mean_absolute_error = float(np.abs(error).mean())
        psnr = float(-10 * np.log10(max(np.square(error).mean(), 1e-30)))
        record_evidence(
            "comparison",
            {
                "maximum_absolute_pixel_error": float(np.abs(error).max()),
                "mean_absolute_error": mean_absolute_error,
                "psnr_db": psnr,
            },
        )
        if "absolute_pixel_error" in limits:
            np.testing.assert_allclose(
                actual, expected, atol=limits["absolute_pixel_error"], rtol=0
            )
        assert mean_absolute_error <= limits["mean_absolute_error"]
        assert psnr >= limits["psnr_db"]
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape), "psnr_db": float(psnr)})
