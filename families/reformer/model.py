# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reformer family builder: one ``text_continuation`` bundle for ``ReformerModelWithLMHead``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import ReformerConfig, load_config

if TYPE_CHECKING:
    from tensorrt_model_connect.bundle_writer import BundleWriter

FAMILY = "reformer"
TASK = "text_continuation"
PRECISIONS = ("fp16", "fp32")
# The runtime tensors (KV cache, logits) are fp32 in every build.
RUNTIME_PRECISION = "fp32"


def runtime_config(config: ReformerConfig, max_cache_length: int) -> dict:
    return {
        "vocab_size": config.vocab_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "head_dim": config.attention_head_size,
        "max_cache_length": max_cache_length,
        "precision": RUNTIME_PRECISION,
        "eos_token_ids": list(config.eos_token_ids),
    }


def build(request, writer: "BundleWriter") -> None:
    """Build one Reformer bundle; every build option is honored or rejected."""
    if request.task != TASK:
        raise ValueError(f"{FAMILY} supports only task={TASK}")
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports only the trt backend")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS:
        raise ValueError(f"{FAMILY} builds at precision fp16 or fp32, got {precision}")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization != "fp8" and quantization is not None:
        raise NotImplementedError(f"{FAMILY} does not support quantization={quantization!r}")
    if quantization == "fp8" and precision != "fp16":
        raise ValueError(f"{FAMILY} quantization fp8 requires precision fp16, got {precision}")
    for name, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
        ("graph_transform", request.graph_transform),
    ):
        if value is not None:
            raise NotImplementedError(f"{FAMILY} does not support {name}")
    if request.max_batch_size != 1:
        raise NotImplementedError(f"{FAMILY} supports only max_batch_size=1")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise NotImplementedError(f"{FAMILY} runs on one GPU without tensor or context parallelism")
    if request.fp32_layers:
        raise NotImplementedError(f"{FAMILY} does not support per-layer precision overrides")
    if request.dynamic_kv_cache:
        raise NotImplementedError("reformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("reformer does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    max_supported = config.max_supported_sequence_length
    max_cache_length = request.max_sequence_length
    if max_cache_length is None:
        max_cache_length = max_supported
    if isinstance(max_cache_length, bool) or not isinstance(max_cache_length, int):
        raise ValueError(f"{FAMILY} max_sequence_length must be an integer")
    if not 1 <= max_cache_length <= max_supported:
        raise ValueError(f"{FAMILY} max_sequence_length must be in [1, {max_supported}]")

    from .graph import build_engine
    from .weights import load_weights

    weights = load_weights(model_dir, config)
    plan = build_engine(
        config,
        weights,
        max_cache_length=max_cache_length,
        verbose=bool(request.verbose),
        precision=precision,
        quantization=quantization,
    )
    del weights
    writer.set_header(family="reformer", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", runtime_config(config, max_cache_length))
