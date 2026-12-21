# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPTBigCode family builder: one ``text_continuation`` bundle for ``GPTBigCodeForCausalLM``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import GPTBigCodeConfig, load_config
from .quantization import (
    FORMATS,
    gemm_input_scales,
    load_activation_scales,
    reject_quantized_checkpoint,
)
from .tokenizer_contract import check_tokenizer, load_tokenizer

if TYPE_CHECKING:
    from tensorrt_model_connect.bundle_writer import BundleWriter

FAMILY = "gpt_bigcode"
TASK = "text_continuation"
# The checkpoint is float32, and float32 is the only precision this family builds.
# runtime.json precision names the cache and logits type, float32 for every graph precision.
PRECISION = "fp32"
PRECISIONS = ("fp16", "fp32")


def _raw_config(model_dir: Path) -> dict:
    import json

    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def runtime_config(config: GPTBigCodeConfig, max_cache_length: int) -> dict:
    return {
        "vocab_size": config.vocab_size,
        "num_hidden_layers": config.n_layer,
        "num_key_value_heads": 1,
        "head_dim": config.head_dim,
        "max_cache_length": max_cache_length,
        "precision": PRECISION,
        "eos_token_ids": list(config.eos_token_ids),
    }


def build(request, writer: "BundleWriter") -> None:
    """Build one GPTBigCode bundle; every build option is honored or rejected."""
    if request.task != TASK:
        raise ValueError(f"{FAMILY} supports only task={TASK}")
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports only the trt backend")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS:
        raise ValueError(f"{FAMILY} builds the float32 checkpoint at fp16 or fp32, got {precision}")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(f"{FAMILY} does not support quantization={quantization!r}")
    if quantization is not None and precision != "fp16":
        raise ValueError(f"{FAMILY} quantization={quantization} requires precision fp16")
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
    if request.graph_transform is not None:
        raise NotImplementedError("gpt_bigcode does not support graph transforms")
    if request.dynamic_kv_cache:
        raise NotImplementedError("gpt_bigcode does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("gpt_bigcode does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    # Bound the size of the dense single-launch prefill profile.
    supported_length = min(config.n_positions, 2048)
    max_cache_length = request.max_sequence_length
    if max_cache_length is None:
        max_cache_length = supported_length
    if isinstance(max_cache_length, bool) or not isinstance(max_cache_length, int):
        raise ValueError(f"{FAMILY} max_sequence_length must be an integer")
    if not 1 <= max_cache_length <= supported_length:
        raise ValueError(f"{FAMILY} max_sequence_length must be in [1, {supported_length}]")
    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    check_tokenizer(load_tokenizer(tokenizer_bytes), config.vocab_size)

    from .graph import build_engine
    from .weights import load_weights

    reject_quantized_checkpoint(_raw_config(model_dir), model_dir)
    fp8_scales = None
    if quantization is not None:
        fp8_scales = gemm_input_scales(config, load_activation_scales(config))
    weights = load_weights(model_dir, config)
    plan = build_engine(
        config,
        weights,
        max_cache_length=max_cache_length,
        verbose=bool(request.verbose),
        precision=precision,
        fp8_scales=fp8_scales,
    )
    del weights
    writer.set_header(family="gpt_bigcode", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", runtime_config(config, max_cache_length))
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
