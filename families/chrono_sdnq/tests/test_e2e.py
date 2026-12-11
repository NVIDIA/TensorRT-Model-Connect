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
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/chrono-sdnq-edit-fp32.json").read_text())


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
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not models and not cases:
        return os.environ.get("TRTMC_E2E") == "1"
    return (not models or bool(models & {MANIFEST["family"], MANIFEST["name"]})) and (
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
    for _ in range(16 * 2 * 28 * 28):
        u, v = uniform(), uniform()
        values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
    return np.asarray(values, dtype=np.float32).reshape(1, 16, 2, 28, 28)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_CHRONO_SDNQ_MODEL_DIR")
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
    target = tmp_path_factory.mktemp("chrono_sdnq") / MANIFEST["bundle"]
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


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    from PIL import Image

    reference_python = os.environ.get("TRTMC_CHRONO_SDNQ_REFERENCE_PYTHON")
    if not reference_python:
        assert MANIFEST["reference_environment"] == "isolated"
        reference_python = prepared_python(ROOT.parents[2], MANIFEST["family"], dict(os.environ))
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
    image = ROOT / "fixtures" / case["name"] / "source.png"
    raw = tmp_path / "source.rgb"
    raw.write_bytes(np.asarray(Image.open(image).convert("RGB")).tobytes())
    noise = initial_noise(case["seed"])
    noise_path = tmp_path / "initial.f32"
    noise.tofile(noise_path)
    data = {key: case[key] for key in ("prompt", "seed", "num_steps", "guidance_scale")}
    data["images"] = [str(raw)]
    if case["replay"]:
        data["initial_latents"] = noise.reshape(-1).tolist()
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_chrono_sdnq_sdk_cpp"),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(224, 224, 3)
        metadata = json.loads(destination.read_text())
    oracle = tmp_path / "reference.json"
    environment = dict(os.environ, SDNQ_USE_TORCH_COMPILE="0", SDNQ_USE_TRITON_MM="0")
    with evidence_stage("reference"):
        subprocess.run(
            [
                reference_python,
                str(ROOT / "reference.py"),
                "--checkpoint",
                str(directory),
                "--input",
                str(source),
                "--image",
                str(image),
                "--noise",
                str(noise_path),
                "--output",
                str(oracle),
            ],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        expected = np.fromfile(str(oracle) + ".f32", dtype=np.float32).reshape(224, 224, 3)
        reference_metadata = json.loads(oracle.read_text())
    record_evidence(
        "thresholds", {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}
    )
    with evidence_stage("compare"):
        assert metadata == {"height": 224, "width": 224, "channels": 3}
        assert reference_metadata["shape"] == [1, 5, 224, 224, 3]
        assert reference_metadata["published_embedding_verified"] is True
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0)
        error = actual.astype(np.float64) - expected.astype(np.float64)
        assert np.abs(error).mean() <= 0.001
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        assert psnr >= 45.0
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", dict(reference_metadata, psnr_db=float(psnr)))
