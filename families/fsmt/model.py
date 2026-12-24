# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one single-GPU FSMT bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import Config
from .quantization import FORMATS, quantize_fsmt, reject_quantized_checkpoint
from .tokenizer import tokenizer_config
from .weights import load_weights

# Build precisions; fp16 is the default (support.py).
PRECISIONS = ("fp16", "fp32")

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if (request.task, request.backend) != (
        "conditional_text_generation",
        "trt",
    ) or request.precision not in PRECISIONS:
        raise ValueError(
            "FSMT requires conditional_text_generation, the trt backend and fp16 or fp32"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("fsmt does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("FSMT requires single-GPU batch-one execution")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("fsmt does not support max_prefill_tokens")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"fsmt quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and request.precision != "fp16":
        raise ValueError("FSMT FP8 quantization builds on the fp16 graph; use precision fp16")
    if quantization is not None:
        reject_quantized_checkpoint(request.model_dir)

    config = Config.from_directory(request.model_dir, request.max_sequence_length)
    tokenizer = tokenizer_config(request.model_dir, config)
    weights = load_weights(request.model_dir, config)
    quant_ctx = None if quantization is None else quantize_fsmt(config, weights, quantization)

    from .graph import build_decoder, build_encoder

    writer.set_header(family="fsmt", task=request.task, backend=request.backend)
    precision = request.precision
    writer.add_bytes(
        "encoder.plan", build_encoder(config, weights, request.verbose, precision, quant_ctx)
    )
    writer.add_bytes(
        "engine.plan", build_decoder(config, weights, request.verbose, precision, quant_ctx)
    )
    writer.add_json(
        "runtime.json",
        {
            "width": config.width,
            "vocab": config.target_vocab,
            "capacity": config.capacity,
            "default_new_tokens": config.default_new_tokens,
            "beams": config.beams,
        },
    )
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_bytes("notices/sacremoses.txt", Path(__file__).with_name("NOTICE").read_bytes())
