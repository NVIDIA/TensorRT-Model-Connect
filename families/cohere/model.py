# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a one-GPU Cohere (Command R) text continuation bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import load_config
from .tokenizer import validate_tokenizer
from .weights import load_weights

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

TASK = "text_continuation"


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.task != TASK or request.backend != "trt" or request.precision.lower() != "fp16":
        raise ValueError("Cohere requires TensorRT, FP16 and text_continuation")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Cohere supports one sequence on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("Cohere supports native FP16 weights")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cohere does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cohere does not support max_prefill_tokens")
    for field, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
    ):
        if value is not None:
            raise ValueError(f"Cohere does not support {field}")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    cache_length = request.max_sequence_length
    if cache_length is None:
        cache_length = config.max_position_embeddings
    if not 1 <= cache_length <= config.max_position_embeddings:
        raise ValueError("Cohere max_sequence_length must be within max_position_embeddings")
    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    tokenizer = validate_tokenizer(tokenizer_bytes.decode("utf-8"))
    vocab_ids = set(tokenizer.get_vocab().values())
    if len(vocab_ids) > config.vocab_size or vocab_ids != set(range(len(vocab_ids))):
        raise ValueError("Cohere tokenizer vocabulary must be contiguous and fit the model")
    if not vocab_ids.issuperset((*config.eos_token_ids, config.bos_token_id)):
        raise ValueError("Cohere BOS and EOS IDs must exist in the tokenizer vocabulary")
    if tokenizer.token_to_id("<BOS_TOKEN>") != config.bos_token_id:
        raise ValueError("Cohere tokenizer BOS must match the model bos_token_id")
    from .graph import PREFILL_CHUNK_TOKENS, build_engine

    weights = load_weights(model_dir, config)
    plan = build_engine(
        config, weights, max_cache_length=cache_length, verbose=bool(request.verbose)
    )
    del weights
    writer.set_header(family="cohere", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "max_cache_length": cache_length,
            "prefill_chunk_tokens": min(PREFILL_CHUNK_TOKENS, cache_length),
            "bos_token_id": config.bos_token_id,
            "eos_token_ids": list(config.eos_token_ids),
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
