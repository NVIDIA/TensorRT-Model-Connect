# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a self-contained I-BERT masked-language-model bundle."""

from __future__ import annotations

from pathlib import Path

from .checkpoint import load_weights
from .config import MAX_TOKENIZER_BYTES, load_config, read_bounded_bytes, validate_tokenizer_json
from .graph import build_engine

_TASK = "masked_text_to_token_scores"
_SUPPORTED_PRECISIONS = ("fp32", "fp16")


def build(request, writer) -> None:
    """Build one single-sequence, single-GPU I-BERT bundle."""
    if request.task != _TASK:
        raise ValueError(f"ibert supports only task {_TASK!r}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"ibert supports only backend 'trt', got {request.backend!r}")
    if request.precision not in _SUPPORTED_PRECISIONS:
        raise ValueError(
            f"ibert supports precisions {_SUPPORTED_PRECISIONS}, got {request.precision!r}"
        )
    if request.quantization not in (None, "none"):
        raise ValueError(f"ibert does not support quantization={request.quantization!r}")
    if request.fp32_layers:
        raise ValueError("ibert does not support fp32_layers overrides")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("ibert supports single-sequence single-GPU execution only")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ibert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ibert does not support max_prefill_tokens")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("ibert does not support mtp_seq_len")
    if any(
        value is not None
        for value in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise ValueError("ibert takes text or token IDs, not image or video dimensions")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)

    tokenizer_path = model_dir / "tokenizer.json"
    tokenizer_bytes = read_bounded_bytes(
        tokenizer_path, MAX_TOKENIZER_BYTES, "I-BERT tokenizer.json"
    )
    tokenizer_summary = validate_tokenizer_json(tokenizer_bytes, config)

    max_usable = config.max_usable_sequence_length
    length = min(512, max_usable) if request.max_sequence_length is None else request.max_sequence_length
    if type(length) is not int or not (2 <= length <= max_usable):
        raise ValueError(f"ibert max_sequence_length must be an int in [2, {max_usable}], got {length!r}")

    weights = load_weights(model_dir, config)
    plan = build_engine(config, weights, length, request.precision, verbose=bool(request.verbose))

    writer.set_header(family="ibert", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": length,
            "vocab_size": config.vocab_size,
            "max_position_embeddings": config.max_position_embeddings,
            "pad_token_id": config.pad_token_id,
            "bos_token_id": config.bos_token_id,
            "eos_token_id": config.eos_token_id,
            "mask_token_id": tokenizer_summary.mask_token_id,
            "vocabulary_id": "ibert",
        },
    )
