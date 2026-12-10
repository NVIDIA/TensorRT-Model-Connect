# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build, run through the public text-to-image CLI, and compare with PRXPipeline."""

import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from .test_tokenizer import assert_tokenization

_MANIFEST = Path(__file__).parent / "manifests" / "prx-1024-t2i-beta.json"


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    config = metafunc.config
    selected_models = set()
    for raw in config.getoption("--e2e-model") or ():
        selected_models.update(name.strip() for name in raw.split(","))
    models_path = config.getoption("--e2e-models-file")
    if models_path:
        selected_models.update(Path(models_path).read_text(encoding="utf-8").splitlines())
    selected_cases = set()
    for raw in config.getoption("--e2e-testcase") or ():
        selected_cases.update(name.strip() for name in raw.split(","))
    cases = []
    for case in manifest["testcases"]:
        name = case["name"]
        if selected_models and not {manifest["family"], manifest["name"], name} & selected_models:
            continue
        if selected_cases and name not in selected_cases:
            continue
        if selected_models or selected_cases:
            cases.append(pytest.param(name, id=name))
        else:
            cases.append(
                pytest.param(name, id=name, marks=pytest.mark.skip(reason="select a PRX E2E case"))
            )
    if not cases and {manifest["family"], manifest["name"]} & selected_models:
        raise pytest.UsageError("Explicit PRX selection matches no E2E cases")
    metafunc.parametrize("case_name", cases)


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"selected PRX E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"selected PRX E2E requires {path}"
    return path


def _reference(root, local, manifest, case, latents):
    import torch
    from diffusers import (
        AutoencoderKL,
        FlowMatchEulerDiscreteScheduler,
        PRXPipeline,
        PRXTransformer2DModel,
    )
    from transformers import AutoTokenizer
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaModuleConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoder

    # The checkpoint includes alternate files in addition to the indexed encoder.
    indexed = local / "indexed_encoder"
    indexed.mkdir()
    index_path = root / "text_encoder" / "model.safetensors.index.json"
    shard_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    for name in {"config.json", index_path.name, *shard_map.values()}:
        assert Path(name).name == name and name not in (".", "..")
        (indexed / name).symlink_to((index_path.parent / name).resolve(strict=True))

    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    config = T5GemmaModuleConfig.from_pretrained(indexed, local_files_only=True)
    encoder = T5GemmaEncoder.from_pretrained(
        indexed, config=config, dtype=dtype, attn_implementation="eager", local_files_only=True
    )
    pipe = PRXPipeline(
        transformer=PRXTransformer2DModel.from_pretrained(
            root / "transformer", torch_dtype=dtype, local_files_only=True
        ),
        vae=AutoencoderKL.from_pretrained(root / "vae", torch_dtype=dtype, local_files_only=True),
        tokenizer=tokenizer,
        text_encoder=encoder,
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            root / "scheduler", local_files_only=True
        ),
        default_sample_size=1024,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    # For these prompts, the reference cleanup leaves the literal native input unchanged.
    for name in ("prompt", "negative_prompt"):
        assert pipe.text_preprocessor.clean_text(case[name]) == case[name]
    height, width = manifest["image_height"], manifest["image_width"]
    restored = latents.reshape(1, height // 16, width // 16, 16, 2, 2).transpose(0, 3, 1, 4, 2, 5)
    restored = np.ascontiguousarray(restored.reshape(1, 16, height // 8, width // 8))
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            output = pipe(
                prompt=case["prompt"],
                negative_prompt=case["negative_prompt"],
                num_inference_steps=case["num_inference_steps"],
                guidance_scale=case["guidance_scale"],
                height=height,
                width=width,
                use_resolution_binning=False,
                tokenizer_max_length=manifest["max_sequence_length"],
                latents=torch.from_numpy(restored).to(device="cuda", dtype=dtype),
                output_type="np",
            ).images[0]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    return np.floor(np.clip(output, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def test_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download
    from PIL import Image

    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    case = next(case for case in manifest["testcases"] if case["name"] == case_name)
    model = Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert_tokenization(native_build / "test_prx_host", model / "tokenizer" / "tokenizer.json")

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model,
            output_path=bundle,
            family=manifest["family"],
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=manifest["image_height"],
            image_width=manifest["image_width"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    height, width = manifest["image_height"], manifest["image_width"]
    generator = np.random.default_rng(case["seed"])
    latents_path = tmp_path / "initial_latents.f32"
    generator.standard_normal((height // 16, width // 16, 64), dtype=np.float32).astype(
        "<f4"
    ).tofile(latents_path)
    latents = np.fromfile(latents_path, dtype="<f4")
    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "negative_prompt": case["negative_prompt"],
            "seed": case["seed"],
            "num_steps": case["num_inference_steps"],
            "guidance_scale": case["guidance_scale"],
            "initial_latents_file": latents_path.name,
            "initial_latents": latents,
        },
    )
    native_path = tmp_path / "native.png"
    command = [
        str(binary),
        "generate-image",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--prompt",
        case["prompt"],
        "--output",
        str(native_path),
        "--initial-latents-raw",
        str(latents_path),
        "--set",
        f"negative_prompt={case['negative_prompt']}",
        "--set",
        f"num_steps={case['num_inference_steps']}",
        "--set",
        f"guidance_scale={case['guidance_scale']}",
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=3600)
    assert result.returncode == 0, result.stderr
    with Image.open(native_path) as image:
        assert image.mode == "RGB"
        native = np.asarray(image)
    reference = _reference(model, tmp_path, manifest, case, latents)
    reference_path = tmp_path / "reference.png"
    Image.fromarray(reference).save(reference_path)
    record_evidence("native", {"image": native_path})
    record_evidence("reference", {"image": reference_path})
    assert native.shape == reference.shape == (height, width, 3)
    error = np.mean((native.astype(np.float64) - reference.astype(np.float64)) ** 2)
    psnr = 10.0 * math.log10(255.0**2 / max(float(error), 1e-12))
    limit = case["min_psnr_db"]
    record_evidence(
        "reference_comparison",
        {
            "label": "PRX generation with shared initial latents",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "psnr",
                    "label": "RGB PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": psnr,
                    "operator": ">=",
                    "expected": limit,
                    "passed": psnr >= limit,
                }
            ],
        },
    )
    assert psnr >= limit, f"native vs Diffusers image PSNR {psnr:.2f} dB (minimum {limit:.2f} dB)"
