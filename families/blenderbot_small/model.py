# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one single-GPU BlenderBot Small conditional text generation bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import Config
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
            "BlenderBot Small requires conditional_text_generation, the trt backend, "
            "and fp16 or fp32"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("blenderbot_small does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("BlenderBot Small requires unquantized single-GPU batch-one execution")

    model_dir = Path(request.model_dir)
    config = Config.from_directory(model_dir, request.max_sequence_length)
    tokenizer = tokenizer_config(model_dir, config)
    weights = load_weights(model_dir, config)

    from .graph import build_decoder, build_encoder

    precision = request.precision

    writer.set_header(family="blenderbot_small", task=request.task, backend=request.backend)
    writer.add_bytes(
        "encoder.plan", build_encoder(config, weights, bool(request.verbose), precision)
    )
    writer.add_bytes(
        "engine.plan", build_decoder(config, weights, bool(request.verbose), precision)
    )
    writer.add_json(
        "runtime.json",
        {
            "d_model": config.d_model,
            "vocab_size": config.vocab_size,
            "capacity": config.capacity,
            "bos_token_id": config.bos_token_id,
            "pad_token_id": config.pad_token_id,
            "eos_token_id": config.eos_token_id,
            "decoder_start_token_id": config.decoder_start_token_id,
            "forced_eos_token_id": config.forced_eos_token_id,
            "default_new_tokens": config.default_new_tokens,
            "min_length": config.min_length,
            "no_repeat_ngram_size": config.no_repeat_ngram_size,
        },
    )
    writer.add_json("tokenizer.json", tokenizer)
