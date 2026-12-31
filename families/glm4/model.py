# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a one-GPU GLM4 text continuation bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import load_config
from .quantization import QUANTIZATIONS, build_quantization
from .tokenizer import validate_tokenizer
from .weights import load_weights

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

TASK = "text_continuation"


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.task != TASK or request.backend != "trt" or request.precision.lower() != "bf16":
        raise ValueError("GLM4 requires TensorRT, BF16 and text_continuation")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("GLM4 supports one sequence on one GPU")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, *QUANTIZATIONS) or request.fp32_layers:
        raise ValueError(
            f"GLM4 supports BF16 weights with --quantization none, {' or '.join(QUANTIZATIONS)}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("glm4 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("glm4 does not support max_prefill_tokens")
    for field, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
    ):
        if value is not None:
            raise ValueError(f"GLM4 does not support {field}")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    cache_length = request.max_sequence_length
    if cache_length is None:
        cache_length = config.max_position_embeddings
    if not 1 <= cache_length <= config.max_position_embeddings:
        raise ValueError("GLM4 max_sequence_length must be within max_position_embeddings")
    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    tokenizer = validate_tokenizer(tokenizer_bytes.decode("utf-8"))
    vocab_ids = set(tokenizer.get_vocab().values())
    if len(vocab_ids) > config.vocab_size or vocab_ids != set(range(len(vocab_ids))):
        raise ValueError("GLM4 tokenizer vocabulary must be contiguous and fit the model")
    if not vocab_ids.issuperset(config.eos_token_ids):
        raise ValueError("GLM4 EOS IDs must exist in the tokenizer vocabulary")
    from .graph import PREFILL_CHUNK_TOKENS, build_engine

    weights = load_weights(model_dir, config)
    quant = None
    if quantization is not None:
        quant = build_quantization(config, weights.final_norm, quantization)
    plan = build_engine(
        config,
        weights,
        max_cache_length=cache_length,
        verbose=bool(request.verbose),
        quant=quant,
    )
    del weights
    writer.set_header(family="glm4", task=request.task, backend=request.backend)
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
            "eos_token_ids": list(config.eos_token_ids),
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
