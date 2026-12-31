# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU segmented BF16 (optionally FP8) GLM-4 MoE text-continuation bundle."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .config import load_config
from .rope import rope_tables
from .tokenizer import validate_tokenizer
from .weights import BF16, CheckpointWeights

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

TASK = "text_continuation"
DEFAULT_MAX_SEQUENCE_LENGTH = 2048
_MAX_ROPE_TABLE_BYTES = 256 << 20
_INT64_MAX = (1 << 63) - 1


def _preflight_runtime_bounds(config, cache_length: int) -> None:
    rope_bytes = cache_length * (config.rotary_dim // 2) * 4 * 2
    if rope_bytes > _MAX_ROPE_TABLE_BYTES:
        raise ValueError("GLM-4 MoE RoPE table exceeds the host memory budget")
    kv_bytes = (
        2
        * config.num_hidden_layers
        * config.num_key_value_heads
        * cache_length
        * config.head_dim
        * 2
    )
    if kv_bytes > _INT64_MAX:
        raise ValueError("GLM-4 MoE KV cache size overflows int64")
    embed_bytes = config.vocab_size * config.hidden_size * 2
    if embed_bytes > _INT64_MAX:
        raise ValueError("GLM-4 MoE embedding table size overflows int64")


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.task != TASK or request.backend != "trt" or request.precision.lower() != "bf16":
        raise ValueError("GLM-4 MoE requires TensorRT, BF16 and text_continuation")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("GLM-4 MoE supports one sequence on one GPU")
    if request.quantization not in (None, "none", "fp8"):
        raise ValueError("GLM-4 MoE supports quantization 'none' or 'fp8'")
    if request.fp32_layers or request.graph_transform is not None:
        raise ValueError("GLM-4 MoE does not support layer overrides or graph transforms")
    if request.dynamic_kv_cache:
        raise NotImplementedError("glm4_moe does not support dynamic_kv_cache")
    for field, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
    ):
        if value is not None:
            raise ValueError(f"GLM-4 MoE does not support {field}")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    cache_length = request.max_sequence_length
    if cache_length is None:
        cache_length = min(DEFAULT_MAX_SEQUENCE_LENGTH, config.max_position_embeddings)
    if type(cache_length) is not int or not 1 <= cache_length <= config.max_position_embeddings:
        raise ValueError("GLM-4 MoE max_sequence_length must be within max_position_embeddings")

    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    tokenizer = validate_tokenizer(tokenizer_bytes.decode("utf-8"))
    vocab_ids = set(tokenizer.get_vocab().values())
    if len(vocab_ids) > config.vocab_size or vocab_ids != set(range(len(vocab_ids))):
        raise ValueError("GLM-4 MoE tokenizer vocabulary must be contiguous and fit the model")
    if not vocab_ids.issuperset(config.eos_token_ids):
        raise ValueError("GLM-4 MoE EOS IDs must exist in the tokenizer vocabulary")
    _preflight_runtime_bounds(config, cache_length)

    from .graph import build_head_engine, build_layer_engine

    with CheckpointWeights(model_dir, config) as weights:
        quant = None
        if request.quantization == "fp8":
            from .quantization import quantize_glm4_moe_fp8

            final_norm = weights.load_head()[0].astype(np.float32)
            quant = quantize_glm4_moe_fp8(config, final_norm, weights.tensor_names())
        cos_fp32, sin_fp32 = rope_tables(config, cache_length)
        cos_bf16 = cos_fp32.astype(BF16)
        sin_bf16 = sin_fp32.astype(BF16)
        del cos_fp32, sin_fp32

        writer.set_header(family="glm4_moe", task=request.task, backend=request.backend)
        embedding = weights.load_embedding()
        writer.add_bytes("embed_tokens.bin", memoryview(embedding.view(np.uint8)))
        del embedding
        gc.collect()

        for layer_idx in range(config.num_hidden_layers):
            layer_weights = weights.load_layer(layer_idx)
            with writer.open_section(f"layer.{layer_idx}.plan") as section:
                build_layer_engine(
                    config,
                    layer_idx,
                    layer_weights,
                    cos_bf16,
                    sin_bf16,
                    max_cache_length=cache_length,
                    verbose=bool(request.verbose),
                    section=section,
                    quant=quant,
                )
            if quant is not None:
                quant.keep_alive.clear()
            del layer_weights
            gc.collect()

        final_norm, lm_head = weights.load_head()
        with writer.open_section("head.plan") as section:
            build_head_engine(
                config,
                final_norm,
                lm_head,
                verbose=bool(request.verbose),
                section=section,
            )
        del final_norm, lm_head
        gc.collect()

    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "max_cache_length": cache_length,
            "eos_token_ids": list(config.eos_token_ids),
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
