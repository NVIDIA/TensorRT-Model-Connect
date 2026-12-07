# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build LongT5 into two native TensorRT engines and a family runtime contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import LongT5Config, sequence_limits
from .tokenizer import tokenizer_bytes

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.task != "conditional_text_generation" or request.backend != "trt":
        raise ValueError("LongT5 requires conditional_text_generation and the trt backend")
    if request.dynamic_kv_cache:
        raise NotImplementedError("longt5 does not support dynamic_kv_cache")
    if request.precision not in ("fp32", "bf16"):
        # fp16 is refused: the encoder's feed-forward activations overflow it.
        raise ValueError("LongT5 supports bf16 and fp32")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("LongT5 requires unquantized batch-one, single-GPU execution")
    limit, slots, target = sequence_limits(request.max_sequence_length)
    cfg = LongT5Config.from_directory(request.model_dir)
    tokenizer = tokenizer_bytes(request.model_dir / "tokenizer.json")

    from .decoder import build_decoder
    from .encoder import build_encoder
    from .weights import load_weights

    weights = load_weights(request.model_dir, cfg)
    writer.set_header(family="longt5", task=request.task, backend=request.backend)
    precision = request.precision
    writer.add_bytes("encoder.plan", build_encoder(cfg, weights, slots, request.verbose, precision))
    writer.add_bytes(
        "engine.plan",
        build_decoder(cfg, weights, slots, target, request.verbose, precision),
    )
    writer.add_json(
        "runtime.json",
        {
            "source_limit": limit,
            "source_slots": slots,
            "target_limit": target,
            "attention_width": cfg.attention_width,
            "decoder_layers": cfg.decoder_layers,
            "global_block_size": cfg.global_block_size,
            "vocab_size": cfg.vocab,
            "decoder_start_token_id": cfg.decoder_start,
            "eos_token_id": cfg.eos,
            "pad_token_id": cfg.pad,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
