# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete Kandinsky 2.2 decoder from its published checkpoint."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "embedding_to_image":
        raise ValueError("kandinsky22 supports embedding_to_image")
    if request.backend != "trt" or request.precision not in ("fp16", "fp32"):
        raise NotImplementedError("kandinsky22 builds backend=trt with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky22 does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("kandinsky22 builds one image on one GPU")
    quantization_mode = request.quantization or "none"
    if quantization_mode not in ("none", "fp8") or request.fp32_layers:
        raise NotImplementedError("kandinsky22 builds fp16 or FP32, optionally FP8 quantized")
    if quantization_mode == "fp8" and request.precision != "fp16":
        raise NotImplementedError("kandinsky22 FP8 quantization builds with precision fp16")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.max_sequence_length is not None
    ):
        raise NotImplementedError("kandinsky22 accepts image embeddings without token sequences")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise NotImplementedError("kandinsky22 builds the 512x512 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "KandinskyV22Pipeline"
    ):
        raise ValueError("kandinsky22 requires KandinskyV22Pipeline")
    import torch
    from diffusers import KandinskyV22Pipeline
    from . import graph, quantization

    pipeline = KandinskyV22Pipeline.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float32
    )
    if (
        pipeline.unet.config.in_channels != 4
        or pipeline.unet.config.out_channels != 8
        or pipeline.unet.config.sample_size != 64
        or pipeline.unet.config.encoder_hid_dim != 1280
        or pipeline.movq_scale_factor != 8
    ):
        raise NotImplementedError("kandinsky22 requires the published UNet and MoVQ geometry")
    schedules = graph.compile_schedules(pipeline.scheduler)
    dtype = torch.float16 if request.precision == "fp16" else torch.float32
    # FP32 weights of the quantized convolutions, taken before the fp16 conversion.
    quant = quantization.quant_context(pipeline.unet) if quantization_mode == "fp8" else None
    writer.set_header(family="kandinsky22", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="kandinsky22-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                graph.DenoisingGraph(pipeline.unet, dtype),
                (torch.zeros(1, 4, 64, 64), torch.ones(1), torch.zeros(1, 1280)),
                ("sample", "timestep", "embedding"),
                "prediction",
                root / "denoiser",
                bool(request.verbose),
                quant=quant,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecodeGraph(pipeline.movq, dtype),
                (torch.zeros(1, 4, 64, 64),),
                ("latents",),
                "image",
                root / "decoder",
                bool(request.verbose),
            ),
        )
    writer.add_json(
        "runtime.json",
        {
            "height": 512,
            "width": 512,
            "embedding_size": 1280,
            "latent_side": 64,
            "latent_channels": 4,
            "schedules": schedules,
        },
    )
