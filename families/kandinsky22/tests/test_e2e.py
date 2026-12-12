# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete official decoder comparison with shared declared noise operands."""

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
MANIFEST = json.loads((ROOT / "manifests/kandinsky22-decoder-fp32.json").read_text())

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


class NoiseStream:
    def __init__(self, seed):
        self.state = seed

    def uniform(self):
        mask = (1 << 64) - 1
        self.state = (self.state + 0x9E3779B97F4A7C15) & mask
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z ^= z >> 31
        return ((z >> 11) + 0.5) * 2**-53

    def normal(self, count):
        result = []
        for _ in range(count):
            u, v = self.uniform(), self.uniform()
            result.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
        return np.asarray(result, dtype=np.float32)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_KANDINSKY22_MODEL_DIR")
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
    target = tmp_path_factory.mktemp("kandinsky22") / MANIFEST["bundle"]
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


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path, monkeypatch):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    case = CASES[case_name]
    directory, target = request.getfixturevalue("checkpoint"), request.getfixturevalue("bundle")
    random = NoiseStream(case["seed"])
    noise = random.normal(4 * 64 * 64).reshape(1, 4, 64, 64)
    positions = np.arange(1280, dtype=np.float64)
    embedding = (0.5 * np.sin(positions * 0.013 + case["embedding_phase"])).astype(np.float32)
    negative = (
        (0.3 * np.cos(positions * 0.021)).astype(np.float32)
        if case["negative"]
        else np.zeros(1280, dtype=np.float32)
    )
    data = {key: case[key] for key in ["seed", "num_steps", "guidance_scale"]}
    data["embedding"] = embedding.tolist()
    if case["negative"]:
        data["negative_embedding"] = negative.tolist()
    if case["replay"]:
        noise = np.zeros_like(noise)
        data["initial_latents"] = noise.reshape(-1).tolist()
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    consumer = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_kandinsky22_sdk_cpp"
    with evidence_stage("native"):
        subprocess.run(
            [
                str(consumer),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(512, 512, 3)
        metadata = json.loads(destination.read_text())
    import torch
    from diffusers import KandinskyV22Pipeline
    import diffusers.schedulers.scheduling_ddpm as original

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with evidence_stage("reference"), torch.inference_mode():
        pipeline = KandinskyV22Pipeline.from_pretrained(
            directory, local_files_only=True, torch_dtype=torch.float32
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)

        # Replace only the random-noise provider. All pretrained modules,
        # classifier-free guidance, DDPM equations and MoVQ decoding are the
        # original pipeline, independent of production family imports.
        def variance_noise(shape, *, device, dtype, **kwargs):
            return torch.from_numpy(random.normal(math.prod(shape)).reshape(shape)).to(
                device=device, dtype=dtype
            )

        with monkeypatch.context() as context:
            context.setattr(original, "randn_tensor", variance_noise)
            expected = pipeline(
                image_embeds=torch.from_numpy(embedding[None]).cuda(),
                negative_image_embeds=torch.from_numpy(negative[None]).cuda(),
                height=512,
                width=512,
                num_inference_steps=case["num_steps"],
                guidance_scale=case["guidance_scale"],
                latents=torch.from_numpy(noise).cuda(),
                output_type="np",
            ).images[0]
        del pipeline
        torch.cuda.empty_cache()
    record_evidence(
        "thresholds", {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}
    )
    with evidence_stage("compare"):
        assert metadata == {"height": 512, "width": 512, "channels": 3}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0)
        error = actual.astype(np.float64) - expected.astype(np.float64)
        assert np.abs(error).mean() <= 0.001
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        assert psnr >= 45.0
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape), "psnr_db": float(psnr)})
