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
MANIFEST = json.loads((ROOT / "manifests/visualcloze-384-fp32.json").read_text())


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


class NoiseStream:
    def __init__(self, seed):
        self.seed = seed
        self.shapes = []

    def uniform(self):
        mask = (1 << 64) - 1
        self.seed = (self.seed + 0x9E3779B97F4A7C15) & mask
        value = self.seed
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        return ((value >> 11) + 0.5) * 2**-53

    def normal(self, shape, generator=None, device=None, dtype=None, layout=None):
        import torch

        self.shapes.append(tuple(shape))
        values = []
        for _ in range(math.prod(shape)):
            u, v = self.uniform(), self.uniform()
            values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
        return torch.tensor(values, dtype=dtype, device=device).reshape(shape)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_VISUALCLOZE_MODEL_DIR")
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
    target = tmp_path_factory.mktemp("visualcloze") / MANIFEST["bundle"]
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


@pytest.fixture
def reference(checkpoint):
    import gc
    import torch
    from diffusers import VisualClozePipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = VisualClozePipeline.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.float32, resolution=384
    ).to("cuda")
    pipeline.generation_pipe.set_progress_bar_config(disable=True)
    yield pipeline.generation_pipe
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path, monkeypatch):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    from PIL import Image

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
    images = [
        Image.open(ROOT / "fixtures" / case["name"] / (name + ".png")).convert("RGB")
        for name in ("example-source", "example-target", "query")
    ]
    paths = []
    for i, image in enumerate(images):
        path = tmp_path / (str(i) + ".rgb")
        path.write_bytes(np.asarray(image).tobytes())
        paths.append(str(path))
    data = {
        key: case[key] for key in ("prompt", "task_prompt", "seed", "num_steps", "guidance_scale")
    }
    data["images"] = paths
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_visualcloze_sdk_cpp"),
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
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32).reshape(384, 384, 3)
        metadata = json.loads(destination.read_text())
    import inspect
    import torch
    import diffusers.models.autoencoders.vae as vae_module

    pipeline = request.getfixturevalue("reference")
    random = NoiseStream(case["seed"])
    with evidence_stage("reference"), torch.inference_mode(), monkeypatch.context() as patch:
        patch.setattr(vae_module, "randn_tensor", random.normal)
        patch.setattr(inspect.getmodule(type(pipeline)), "randn_tensor", random.normal)
        expected = pipeline(
            task_prompt=case["task_prompt"],
            content_prompt=case["prompt"],
            image=[[images[0], images[1]], [images[2], None]],
            num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"],
            max_sequence_length=512,
            generator=torch.Generator("cuda").manual_seed(case["seed"]),
            output_type="np",
        ).images[0]
    assert random.shapes == [(1, 16, 48, 96), (1, 16, 48, 96), (1, 2304, 64)]
    record_evidence(
        "thresholds", {"absolute_pixel_error": 0.002, "mean_absolute_error": 0.001, "psnr_db": 45.0}
    )
    with evidence_stage("compare"):
        assert metadata == {"height": 384, "width": 384, "channels": 3}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0)
        error = actual.astype(np.float64) - expected.astype(np.float64)
        assert np.abs(error).mean() <= 0.001
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        assert psnr >= 45.0
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape), "psnr_db": float(psnr)})
