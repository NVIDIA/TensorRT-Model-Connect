# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a SkyReels V2 bundle for the native text-to-video Task."""

from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import parse_json, validate_checkpoint, validate_tokenizer
from .profile import PRODUCTION, Profile
from .quantization import QUANTIZATIONS

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if (
        request.family != "skyreels_v2"
        or request.task != "text_to_video"
        or request.backend != "trt"
    ):
        raise ValueError(
            "SkyReels V2 requires family=skyreels_v2, task=text_to_video and backend=trt"
        )
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.precision not in ("bf16", "bfloat16"):
        raise ValueError("SkyReels V2 requires BF16")
    if quantization is not None and quantization not in QUANTIZATIONS:
        raise ValueError(
            f"SkyReels V2 supports quantization {QUANTIZATIONS} or none, "
            f"got {request.quantization!r}"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("SkyReels V2 requires batch size one on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("skyreels_v2 does not support dynamic_kv_cache")
    if (
        request.max_sequence_length is not None
        or request.mtp_seq_len is not None
        or request.fp32_layers
        or request.graph_transform is not None
    ):
        raise ValueError("SkyReels V2 requires the fixed text encoder and denoising graph")

    profile = Profile(
        width=PRODUCTION.width if request.image_width is None else request.image_width,
        height=PRODUCTION.height if request.image_height is None else request.image_height,
        frames=PRODUCTION.frames if request.video_num_frames is None else request.video_num_frames,
    )
    root = Path(request.model_dir)
    config = validate_checkpoint(root)
    tokenizer = root / "tokenizer/tokenizer.json"
    tokenizer_bytes = tokenizer.read_bytes()
    validate_tokenizer(parse_json(tokenizer_bytes, tokenizer))

    quant = None
    if quantization is not None:
        from .checkpoint import BLOCKS
        from .quantization import NVFP4_RECIPE, build_quant_context

        nvfp4 = ()
        if quantization == "nvfp4":
            import torch

            if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
                raise ValueError("SkyReels V2 NVFP4 requires a Blackwell GPU")
            nvfp4 = NVFP4_RECIPE
        quant = build_quant_context(root, BLOCKS, nvfp4=nvfp4)

    from .denoiser import build_denoiser
    from .text_encoder import build_text_encoder
    from .vae import build_decoder

    writer.set_header(family="skyreels_v2", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_bytes(
        "text_encoder.plan", build_text_encoder(root / "text_encoder", request.verbose)
    )
    writer.add_bytes(
        "denoiser.plan", build_denoiser(root / "transformer", profile, request.verbose, quant)
    )
    initializer, cache = build_decoder(
        root / "vae", profile, config, first_frame=True, verbose=request.verbose
    )
    writer.add_bytes("vae.first_frame.plan", initializer)
    del initializer
    recurrent, recurrent_cache = build_decoder(
        root / "vae", profile, config, first_frame=False, verbose=request.verbose
    )
    if recurrent_cache != cache:
        raise RuntimeError("SkyReels V2 VAE initializer and recurrence have different caches")
    writer.add_bytes("vae.plan", recurrent)
    writer.add_json(
        "runtime.json",
        {
            "width": profile.width,
            "height": profile.height,
            "frames": profile.frames,
            "cache": cache,
        },
    )
