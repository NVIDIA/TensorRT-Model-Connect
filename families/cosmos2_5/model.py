# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the native Cosmos Transfer2.5 Edge bundle."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import resolve_edge_controlnet
from .denoiser import build_denoiser
from .face_detector import build_face_detector
from .guard_checkpoint import guard_configuration, guardrail_snapshots
from .guard_encoder import build_guard_encoder
from .prompt_encoder import MAX_TOKENS, build_prompt_encoder
from .vae import build_vae, latent_layout

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def vae_statistics(config_path: Path) -> tuple[list[float], list[float]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("_class_name") != "AutoencoderKLWan":
        raise ValueError("Cosmos Transfer2.5 requires the Wan VAE configuration")

    def values(key):
        array = config.get(key)
        if (
            not isinstance(array, list)
            or len(array) != 16
            or any(
                type(value) not in (int, float) or not -3.4e38 <= value <= 3.4e38 for value in array
            )
        ):
            raise ValueError(f"Wan VAE {key} must contain 16 finite float32 values")
        return array

    mean = values("latents_mean")
    std = values("latents_std")
    if any(value < 1.17549435e-38 for value in std):
        raise ValueError("Wan VAE latents_std must contain positive normal float32 values")
    return mean, std


def default_negative_prompt() -> str:
    from diffusers.pipelines.cosmos.pipeline_cosmos2_5_transfer import DEFAULT_NEGATIVE_PROMPT

    return DEFAULT_NEGATIVE_PROMPT


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Write the plans, tokenizer and fixed video geometry consumed by the native family."""
    if request.task != "video_text_to_video_edit":
        raise ValueError("Cosmos Transfer2.5 requires task=video_text_to_video_edit")
    if request.backend != "trt":
        raise ValueError("Cosmos Transfer2.5 requires backend=trt")
    if request.precision != "bf16":
        raise ValueError("Cosmos Transfer2.5 requires precision=bf16")
    if request.max_batch_size != 1:
        raise ValueError("Cosmos Transfer2.5 requires batch size one")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("Cosmos Transfer2.5 supports one GPU")
    if request.quantization not in (None, "none", "fp8"):
        raise ValueError("Cosmos Transfer2.5 quantization must be none or fp8")
    if request.fp32_layers:
        raise ValueError("Cosmos Transfer2.5 uses the checkpoint's fixed precision")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cosmos2_5 does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None or request.graph_transform is not None:
        raise ValueError("Cosmos Transfer2.5 does not support MTP or graph transforms")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cosmos2_5 does not support max_prefill_tokens")
    if request.max_sequence_length not in (None, MAX_TOKENS):
        raise ValueError(f"Cosmos Transfer2.5 requires {MAX_TOKENS} prompt tokens")

    frames = request.video_num_frames or 93
    height = request.image_height or 704
    width = request.image_width or 1280
    model_height, model_width = (
        (704, 960) if (frames, height, width) == (9, 256, 448) else (height, width)
    )
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and (height, width) != (model_height, model_width):
        raise ValueError(
            "Cosmos Transfer2.5 quantization requires the BF16 profile (request dimensions "
            "equal to the model dimensions)"
        )
    layout = latent_layout(frames, model_height, model_width)
    model_dir = request.model_dir
    vae_dir = model_dir / "vae"
    mean, std = vae_statistics(vae_dir / "config.json")
    tokenizer = (model_dir / "tokenizer" / "tokenizer.json").read_bytes()
    controlnet = resolve_edge_controlnet()
    safety, guard = guardrail_snapshots()
    guard_config = guard_configuration(safety, guard)
    guard_tokenizer = (guard / "tokenizer.json").read_bytes()
    transformer = model_dir / "transformer" / "diffusion_pytorch_model.safetensors"
    vae = vae_dir / "diffusion_pytorch_model.safetensors"

    writer.set_header(family="cosmos2_5", task=request.task, backend=request.backend)
    geometry = {
        "frames": frames,
        "height": height,
        "width": width,
        "latents_mean": mean,
        "latents_std": std,
        "negative_prompt": default_negative_prompt(),
    }
    fp32_compute = (height, width) != (model_height, model_width)
    if fp32_compute:
        geometry.update(model_height=model_height, model_width=model_width, fp32_compute=True)
    writer.add_json("runtime.json", geometry)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_bytes(
        "prompt.plan",
        build_prompt_encoder(
            model_dir / "text_encoder", verbose=request.verbose, fp32_compute=fp32_compute
        ),
    )
    writer.add_bytes(
        "velocity.plan",
        build_denoiser(
            transformer,
            controlnet,
            layout,
            verbose=request.verbose,
            fp32_compute=fp32_compute,
            quantization=quantization,
        ),
    )
    for role, encode in (("encode", True), ("decode", False)):
        if layout.frames > 3:
            writer.add_bytes(
                f"vae_{role}_first.plan",
                build_vae(vae, layout, encode=encode, verbose=request.verbose, step="first"),
            )
            plan = build_vae(vae, layout, encode=encode, verbose=request.verbose, step="next")
        else:
            plan = build_vae(vae, layout, encode=encode, verbose=request.verbose)
        writer.add_bytes(f"vae_{role}.plan", plan)
        del plan
    writer.add_json("guard.json", guard_config)
    writer.add_bytes("guard_tokenizer.json", guard_tokenizer)
    writer.add_bytes(
        "prompt_guard.plan",
        build_guard_encoder(guard / "model.safetensors", verbose=request.verbose),
    )
    writer.add_bytes(
        "face_guard.plan",
        build_face_detector(
            safety / "face_blur_filter" / "Resnet50_Final.pth",
            model_height,
            model_width,
            verbose=request.verbose,
        ),
    )
