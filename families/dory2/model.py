# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU BF16 Dory2.0 text continuation bundle with three dual-profile engines.

``quantization="fp8"`` adds FP8 GEMMs for the decoder projections (``quantization.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import tensorrt as trt

from .checkpoint import load_weights
from .config import Dory2Config, read_eos_token_ids, read_json
from .graph import (
    define_input_network,
    define_output_network,
    define_recurrent_network,
    precompute_loop_tables,
)
from .native_kernels import ensure_gdp_kernels
from .tokenizer import validated_tokenizer

_MAX_PREFILL_CHUNK = 512


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _build_dual_profile_plan(
    builder: trt.Builder,
    network: trt.INetworkDefinition,
    dynamic_shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
    decode_shapes: dict[str, tuple[int, ...]],
    stage_name: str,
    quant=None,
) -> trt.IHostMemory:
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(config)

    prefill_profile = builder.create_optimization_profile()
    for name, (min_shape, opt_shape, max_shape) in dynamic_shapes.items():
        prefill_profile.set_shape(name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(prefill_profile)

    decode_profile = builder.create_optimization_profile()
    for name, shape in decode_shapes.items():
        decode_profile.set_shape(name, shape, shape, shape)
    config.add_optimization_profile(decode_profile)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the Dory2 {stage_name} engine")
    return plan


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if (request.task, request.backend, request.precision) != ("text_continuation", "trt", "bf16"):
        raise ValueError("Dory2 requires text_continuation with the trt backend at bf16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("Dory2 requires batch one and a single GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("dory2 does not support dynamic_kv_cache")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise ValueError("Dory2 does not support MTP or precision overrides")
    if request.quantization not in (None, "none", "fp8"):
        raise ValueError("Dory2 supports quantization none or fp8")
    if any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames)):
        raise ValueError("Dory2 accepts text only")

    directory = Path(request.model_dir)
    cfg = Dory2Config.from_dict(read_json(directory / "config.json"))
    max_cache = request.max_sequence_length
    if max_cache is None:
        max_cache = min(4096, cfg.max_position_embeddings)
    if type(max_cache) is not int or not 2 <= max_cache <= cfg.max_position_embeddings:
        raise ValueError("Dory2 context length is outside the checkpoint's supported range")

    eos_ids = read_eos_token_ids(directory, cfg)
    tokenizer_bytes, token_count = validated_tokenizer(directory / "tokenizer.json", cfg.vocab_size, eos_ids)
    ensure_gdp_kernels()
    weights = load_weights(directory, cfg)
    weights["lm_head.weight"] = weights["lm_head.weight"][:token_count]
    tables = precompute_loop_tables(cfg, weights)
    quant = None
    if request.quantization == "fp8":
        from .quantization import decoder_quantization

        quant = decoder_quantization(cfg, weights["model.norm_f.weight"], request.quantization)

    max_prefill_chunk = min(max_cache, _MAX_PREFILL_CHUNK)
    opt_chunk = min(64, max_prefill_chunk)
    h = cfg.hidden_size

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)

    writer.set_header(family="dory2", task=request.task, backend=request.backend)

    # 1. Input block engine
    in_net = builder.create_network(net_flags)
    in_graph = define_input_network(in_net, cfg, weights, max_cache, max_prefill_chunk, quant)
    in_plan = _build_dual_profile_plan(
        builder,
        in_net,
        {"token_id": ((1,), (opt_chunk,), (max_prefill_chunk,))},
        {"token_id": (1,)},
        "input",
        quant,
    )
    del in_graph, in_net
    with writer.open_section("input.plan") as section:
        section.write(in_plan)
    del in_plan

    # 2. Shared recurrent block engine (single copy of weights reused across loops 1..n_recurrent_loops)
    rec_net = builder.create_network(net_flags)
    rec_graph = define_recurrent_network(
        rec_net, cfg, weights, max_cache, max_prefill_chunk, tables, quant
    )
    rec_plan = _build_dual_profile_plan(
        builder,
        rec_net,
        {
            "state": ((1, h), (opt_chunk, h), (max_prefill_chunk, h)),
            "input_h": ((1, h), (opt_chunk, h), (max_prefill_chunk, h)),
        },
        {"state": (1, h), "input_h": (1, h)},
        "recurrent",
        quant,
    )
    del rec_graph, rec_net
    with writer.open_section("recurrent.plan") as section:
        section.write(rec_plan)
    del rec_plan

    # 3. Output block engine
    out_net = builder.create_network(net_flags)
    out_graph = define_output_network(
        out_net, cfg, weights, max_cache, max_prefill_chunk, tables, quant
    )
    out_plan = _build_dual_profile_plan(
        builder,
        out_net,
        {"state": ((1, h), (opt_chunk, h), (max_prefill_chunk, h))},
        {"state": (1, h)},
        "output",
        quant,
    )
    del out_graph, out_net, tables, weights, quant
    with writer.open_section("output.plan") as section:
        section.write(out_plan)
    del out_plan

    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    runtime_metadata = {
        "vocab_size": token_count,
        "hidden_size": cfg.hidden_size,
        "eos_token_ids": list(eos_ids),
        "max_cache_length": max_cache,
        "max_prefill_chunk": max_prefill_chunk,
        "layer_types": list(cfg.layer_types),
        "n_input_layers": cfg.n_input_layers,
        "n_recurrent_layers": cfg.n_recurrent_layers,
        "n_output_layers": cfg.n_output_layers,
        "n_recurrent_loops": cfg.n_recurrent_loops,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "conv_shape": [cfg.linear_conv_kernel_dim - 1, cfg.conv_width],
        "state_shape": list(cfg.recurrent_shape),
        "decoder_mode": "modular_three_stage_dual_profile",
    }
    writer.add_json("runtime.json", runtime_metadata)
