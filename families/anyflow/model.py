# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the AnyFlow 1.3B native bundle."""

from typing import TYPE_CHECKING

from .model_config import TEXT_TOKENS, VideoProfile

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if request.task not in ("video_text_to_video_edit", "text_to_video"):
        raise ValueError("AnyFlow requires a text-to-video or video-edit Task")
    if request.backend != "trt" or request.precision != "bf16":
        raise ValueError("AnyFlow requires backend=trt and precision=bf16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("AnyFlow requires one batch item and one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("AnyFlow requires its fixed mixed-precision policy")
    if request.dynamic_kv_cache:
        raise NotImplementedError("anyflow does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("anyflow does not support max_prefill_tokens")
    if request.mtp_seq_len is not None or request.graph_transform is not None:
        raise ValueError("AnyFlow does not support MTP or graph transforms")
    if request.max_sequence_length not in (None, TEXT_TOKENS):
        raise ValueError("AnyFlow requires a 512-token text profile")

    profile = VideoProfile(
        480 if request.image_height is None else request.image_height,
        832 if request.image_width is None else request.image_width,
        17 if request.video_num_frames is None else request.video_num_frames,
    )
    video_edit = request.task == "video_text_to_video_edit"
    if video_edit and profile.frames < 5:
        raise ValueError("AnyFlow video editing requires an output of at least five frames")
    # A causal encoder allows shorter prefixes in this static profile by
    # placing zero frames after the prefix and taking only its valid latents.
    prefix_frames = min(17, profile.frames - 4) if video_edit else 0

    from .checkpoint import validate_checkpoint, validate_tokenizer
    from .denoiser_builder import build_denoiser
    from .prompt_tables import prompt_tables
    from .text_encoder_builder import build_text_encoder
    from .vae_builder import build_vae

    root = request.model_dir
    vae = validate_checkpoint(root)
    tokenizer = validate_tokenizer(root)
    writer.set_header(family="anyflow", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.model", tokenizer)
    writer.add_json("prompt_tables.json", prompt_tables())
    writer.add_json(
        "runtime.json",
        {
            "height": profile.height,
            "width": profile.width,
            "frames": profile.frames,
            "prefix_frames": prefix_frames,
            "mean": vae["latents_mean"],
            "std": vae["latents_std"],
        },
    )
    writer.add_bytes(
        "text_encoder.plan", build_text_encoder(root / "text_encoder", verbose=request.verbose)
    )
    writer.add_bytes(
        "denoiser.plan", build_denoiser(root / "transformer", profile, verbose=request.verbose)
    )
    if video_edit:
        writer.add_bytes(
            "vae_encoder.plan",
            build_vae(root / "vae", profile, prefix_frames=prefix_frames, verbose=request.verbose),
        )
    writer.add_bytes(
        "vae_decoder.first.plan",
        build_vae(root / "vae", profile, decode_first=True, verbose=request.verbose),
    )
    if profile.frames > 1:
        writer.add_bytes(
            "vae_decoder.step.plan",
            build_vae(root / "vae", profile, decode_first=False, verbose=request.verbose),
        )
