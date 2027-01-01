# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text-conditioned image oracle, including initialization and replay."""

import json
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
MANIFEST = next(m for m in MANIFESTS if m["name"] == "dreamlite-base-fp32")
assert all(
    (m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    for m in MANIFESTS
)
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Bounds of the fp32 cases; reduced-precision cases carry their own in the manifest.
BOUNDS = {"pixel_atol": 0.002, "pixel_mean_atol": 0.001, "psnr_db": 45.0}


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


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_DREAMLITE_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("dreamlite") / manifest["bundle"]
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

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import (
        DreamLitePipeline,
        DreamLiteUNetModel,
        AutoencoderTiny,
        FlowMatchEulerDiscreteScheduler,
    )
    from transformers import Qwen3VLForConditionalGeneration, Qwen2TokenizerFast, Qwen3VLProcessor

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = DreamLitePipeline(
        unet=DreamLiteUNetModel.from_pretrained(
            checkpoint / "unet", local_files_only=True, torch_dtype=torch.float32
        ),
        vae=AutoencoderTiny.from_pretrained(
            checkpoint / "vae", local_files_only=True, torch_dtype=torch.float32
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            checkpoint / "scheduler", local_files_only=True
        ),
        text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint / "text_encoder", local_files_only=True, dtype=torch.float32
        ),
        tokenizer=Qwen2TokenizerFast.from_pretrained(
            checkpoint / "tokenizer", local_files_only=True
        ),
        processor=Qwen3VLProcessor.from_pretrained(checkpoint / "processor", local_files_only=True),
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
    data = {key: case[key] for key in ("prompt", "seed", "num_steps", "guidance_scale")}
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    with evidence_stage("native"):
        subprocess.run(
            [
                str(
                    Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
                    / "test_dreamlite_sdk_cpp"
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
                generator=torch.Generator("cpu").manual_seed(case["seed"]),
                max_sequence_length=200,
                output_type="np",
            ).images[0]
        finally:
            # Keep the checkpoint in host memory between cases so the native
            # consumer can load all three engines independently on this GPU.
            pipeline.to("cpu")
            torch.cuda.empty_cache()
    record_evidence(
        "thresholds",
        {
            "absolute_pixel_error": bounds["pixel_atol"],
            "mean_absolute_error": bounds["pixel_mean_atol"],
            "psnr_db": bounds["psnr_db"],
        },
    )
    with evidence_stage("compare"):
        assert metadata == {"height": 512, "width": 512, "channels": 3}
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        error = actual.astype(np.float64) - expected.astype(np.float64)
        psnr = -10 * np.log10(max(np.square(error).mean(), 1e-30))
        print(
            f"{case_name}: largest pixel error {np.abs(error).max():.4g}, "
            f"mean {np.abs(error).mean():.4g}, PSNR {psnr:.2f} dB"
        )
        np.testing.assert_allclose(actual, expected, atol=bounds["pixel_atol"], rtol=0)
        assert np.abs(error).mean() <= bounds["pixel_mean_atol"]
        assert psnr >= bounds["psnr_db"]
    record_evidence("native", {"pixels": str(destination) + ".f32"})
    record_evidence("reference", {"shape": list(expected.shape), "psnr_db": float(psnr)})
