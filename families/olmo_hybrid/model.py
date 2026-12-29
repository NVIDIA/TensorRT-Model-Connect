# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU BF16 Olmo Hybrid text continuation bundle (FP8 optional)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import tensorrt as trt

from .checkpoint import load_weights
from .config import ModelConfig, read_json
from .graph import define_dynamic_network
from .native_kernels import ensure_gdn_kernels
from .tokenizer import validated_tokenizer

_MAX_PREFILL_CHUNK = 1024


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if (request.task, request.backend, request.precision) != ("text_continuation", "trt", "bf16"):
        raise ValueError("Olmo Hybrid requires text_continuation with the trt backend at bf16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("Olmo Hybrid requires batch one and a single GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("olmo_hybrid does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("olmo_hybrid does not support max_prefill_tokens")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise ValueError("Olmo Hybrid does not support MTP or precision overrides")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"Olmo Hybrid quantization must be none or fp8, not {quantization!r}")
    if any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames)):
        raise ValueError("Olmo Hybrid accepts text only")
    directory = Path(request.model_dir)
    cfg = ModelConfig.from_dict(read_json(directory / "config.json"))
    max_cache = request.max_sequence_length
    if max_cache is None:
        max_cache = min(4096, cfg.max_position_embeddings)
    if type(max_cache) is not int or not 2 <= max_cache <= cfg.max_position_embeddings:
        raise ValueError("Olmo Hybrid context length is outside the checkpoint's supported range")
    tokenizer_bytes, token_count = validated_tokenizer(directory / "tokenizer.json", cfg.vocab_size, cfg.eos_token_id)
    ensure_gdn_kernels()
    weights = load_weights(directory, cfg)
    weights["lm_head.weight"] = weights["lm_head.weight"][:token_count]
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(cfg, weights["model.norm.weight"], quantization)

    max_prefill_chunk = min(max_cache, _MAX_PREFILL_CHUNK)

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(config)
    graph = define_dynamic_network(network, cfg, weights, max_cache, max_prefill_chunk, quant)
    opt_chunk = min(128, max_prefill_chunk)
    prefill_profile = builder.create_optimization_profile()
    prefill_profile.set_shape("token_id", (1,), (opt_chunk,), (max_prefill_chunk,))
    config.add_optimization_profile(prefill_profile)
    decode_profile = builder.create_optimization_profile()
    decode_profile.set_shape("token_id", (1,), (1,), (1,))
    config.add_optimization_profile(decode_profile)
    plan = builder.build_serialized_network(network, config)
    del graph, weights, quant
    if plan is None:
        raise RuntimeError("TensorRT failed to build the Olmo Hybrid engine")

    writer.set_header(family="olmo_hybrid", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        section.write(plan)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    runtime_metadata = {
        "vocab_size": token_count,
        "eos_token_id": cfg.eos_token_id,
        "max_cache_length": max_cache,
        "kv_width": cfg.kv_width,
        "layer_types": cfg.layer_types,
        "conv_shape": (cfg.kernel_size - 1, cfg.conv_width),
        "state_shape": cfg.recurrent_shape,
        "decoder_mode": "dual_profile_native_kv",
        "num_attention_heads": cfg.num_attention_heads,
        "max_prefill_chunk": max_prefill_chunk,
    }
    writer.add_json("runtime.json", runtime_metadata)
