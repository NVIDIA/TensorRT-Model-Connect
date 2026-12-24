# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CTRL family builder: one ``text_continuation`` bundle for ``CTRLLMHeadModel``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import CtrlConfig, load_config
from .quantization import make_quant_context
from .tokenizer_contract import tokenizer_bytes

if TYPE_CHECKING:
    from tensorrt_model_connect.bundle_writer import BundleWriter

FAMILY = "ctrl"
TASK = "text_continuation"
# The checkpoint is float32. fp16 is the default build precision; bf16 and fp32 are also
# built. The engine inputs and outputs (KV cache and logits) are float32 in every precision.
PRECISIONS = ("fp16", "bf16", "fp32")


def runtime_config(config: CtrlConfig, max_cache_length: int, precision: str = "fp32") -> dict:
    return {
        "vocab_size": config.vocab_size,
        "num_hidden_layers": config.n_layer,
        "num_attention_heads": config.n_head,
        "head_dim": config.head_dim,
        "max_cache_length": max_cache_length,
        "precision": precision,
        "eos_token_ids": list(config.eos_token_ids),
    }


def build(request, writer: "BundleWriter") -> None:
    """Build one CTRL bundle; every build option is honored or rejected."""
    if request.task != TASK:
        raise ValueError(f"{FAMILY} supports only task={TASK}")
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports only the trt backend")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS:
        raise ValueError(f"{FAMILY} builds at fp16, bf16 or fp32, got {precision}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"{FAMILY} supports quantization fp8 or none, got {request.quantization!r}"
        )
    quantized = request.quantization == "fp8"
    if quantized and precision == "fp32":
        raise NotImplementedError(f"{FAMILY} fp8 builds need precision fp16 or bf16")
    for name, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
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
        raise NotImplementedError("ctrl does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ctrl does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    # The published tokenizer prescribes a 256-token default context budget.
    max_cache_length = request.max_sequence_length
    if max_cache_length is None:
        max_cache_length = min(config.n_positions, 256)
    if isinstance(max_cache_length, bool) or not isinstance(max_cache_length, int):
        raise ValueError(f"{FAMILY} max_sequence_length must be an integer")
    if not 1 <= max_cache_length <= config.n_positions:
        raise ValueError(f"{FAMILY} max_sequence_length must be in [1, {config.n_positions}]")
    tokenizer = tokenizer_bytes(model_dir, config.vocab_size)

    from .graph import build_engine
    from .weights import load_weights

    weights = load_weights(model_dir, config)
    # The projections are quantized from the original checkpoint while the graph is built,
    # with the stored activation scales. Quantized weights are never stored.
    quant_ctx = make_quant_context(weights, config) if quantized else None
    plan = build_engine(
        config,
        weights,
        max_cache_length=max_cache_length,
        verbose=bool(request.verbose),
        precision=precision,
        quant_ctx=quant_ctx,
    )
    del weights
    writer.set_header(family="ctrl", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", runtime_config(config, max_cache_length, precision))
    writer.add_bytes("tokenizer.json", tokenizer)
