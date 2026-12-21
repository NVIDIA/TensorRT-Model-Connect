# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-MoE language decoder TensorRT stage composition and serialization."""

from __future__ import annotations

import gc

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig
from .delta_attention import delta_attention_sublayer
from .moe import combine_experts, route_experts, routed_experts, write_layer_expert_stacks
from .ple import lexical_injection, write_ngram_table
from .residual import collapse_residual
from .sparse_attention import sparse_attention_sublayer
from .trt_ops import TrtGraph


def embed_tokens(
    g: TrtGraph,
    token_ids: trt.ITensor,
    media_mask: trt.ITensor,
    media_vectors: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    config: Qwen4MoeTextConfig,
) -> trt.ITensor:
    """Gather token embeddings, substitute visual vectors where masked, and broadcast to hc streams."""
    w = checkpoint.bf16(
        "model.language_model.embed_tokens.weight", (config.vocab_size, config.hidden_size)
    )
    embedded = g.gather(g.const(w), token_ids, 0)
    zero = g.const(np.zeros((1, 1), dtype=np.int32))
    mask = g.elt(media_mask, zero, trt.ElementWiseOperation.GREATER)
    selected = g.n.add_select(mask, media_vectors, embedded).get_output(0)
    return g.concat([selected] * config.hc_count, axis=1)


def token_logits(
    g: TrtGraph,
    hyper: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    config: Qwen4MoeTextConfig,
) -> trt.ITensor:
    """Collapse residual streams through hyper_connection_mixer and project to FP32 logits."""
    last = collapse_residual(g, hyper, checkpoint, config)
    head_key = (
        "model.language_model.embed_tokens.weight"
        if config.tie_word_embeddings
        else "lm_head.weight"
    )
    w = checkpoint.bf16(head_key, (config.vocab_size, config.hidden_size))
    return g.linear(last, w, out_dtype=trt.float32, fp32_accum=True)


def decoder_layer(
    g: TrtGraph,
    hyper: trt.ITensor,
    state: dict[str, trt.ITensor],
    checkpoint: SafetensorsCheckpoint,
    config: Qwen4MoeTextConfig,
    layer_idx: int,
    max_chunk: int,
    *,
    use_byok_gdn: bool | None = None,
) -> dict[str, trt.ITensor]:
    """Compose one Qwen4-MoE decoder layer up to MoE routing (experts run in the MoE engines)."""
    updated: dict[str, trt.ITensor] = {}
    if layer_idx + 1 in config.ple_layer_ids:
        hyper, updated["new_lexical_history"] = lexical_injection(
            g,
            state["lexical_embeddings"],
            hyper,
            state["lexical_history"],
            checkpoint,
            layer_idx,
            config,
        )

    kind = config.layer_types[layer_idx]
    if kind == "linear_attention":
        hyper, (updated["new_history"], updated["new_state"]) = delta_attention_sublayer(
            g,
            hyper,
            state["history"],
            state["state"],
            checkpoint,
            layer_idx,
            config,
            max_chunk,
            use_byok=use_byok_gdn,
        )
    elif kind == "full_attention":
        past = (state["key"], state["value"], state["index_key"])
        hyper, (new_k_rows, new_v_rows, new_ik_rows) = sparse_attention_sublayer(
            g, hyper, state["position"], state["rotary"], past, checkpoint, layer_idx, config
        )
        updated["new_key"] = new_k_rows
        updated["new_value"] = new_v_rows
        updated["new_index_key"] = new_ik_rows
    else:
        raise ValueError(f"Unsupported Qwen4-MoE attention type: {kind!r}")

    h, ids, weights, shared, inject = route_experts(g, hyper, checkpoint, layer_idx, config)
    return {
        "skip": hyper,
        "tokens": h,
        "selected": ids,
        "weights": weights,
        "shared": shared,
        "inject": inject,
        **updated,
    }


def _build_and_write_plan(
    writer,
    section: str,
    chunk: int,
    define,
    *,
    max_rows_override: int | None = None,
    opt_rows_override: int | None = None,
    min_rows: int = 1,
    dual_profile: bool = False,
    verbose: bool = False,
) -> None:
    max_rows = chunk if max_rows_override is None else max_rows_override
    opt_rows = min(64, max_rows) if opt_rows_override is None else min(opt_rows_override, max_rows)
    opt_rows = max(opt_rows, min_rows)
    use_dual = bool(dual_profile and max_rows > 1)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    profile = builder.create_optimization_profile()
    decode_profile = builder.create_optimization_profile() if use_dual else None
    g = TrtGraph(network)

    def _rows(name: str, dtype: trt.DataType, *tail: int) -> trt.ITensor:
        tensor = network.add_input(name, dtype, (-1, *tail))
        tensor.set_dimension_name(0, "token_rows")
        profile.set_shape(name, (min_rows, *tail), (opt_rows, *tail), (max_rows, *tail))
        if decode_profile is not None:
            decode_profile.set_shape(name, (1, *tail), (1, *tail), (1, *tail))
        return tensor

    for name, tensor in define(g, _rows).items():
        tensor.name = name
        network.mark_output(tensor)

    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = 3
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.add_optimization_profile(profile)
    if decode_profile is not None:
        cfg.add_optimization_profile(decode_profile)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build Qwen4-MoE stage {section}")
    with writer.open_section(section) as sink:
        sink.write(memoryview(plan))
    del plan
    gc.collect()


def write_language_decoder(
    checkpoint: SafetensorsCheckpoint,
    writer,
    config: Qwen4MoeTextConfig,
    *,
    chunk: int,
    capacity: int,
    use_byok_gdn: bool | None = None,
    verbose: bool = False,
) -> None:
    """Build and serialize all language decoder TRT plans, PLE table, and BF16 expert stacks."""
    if chunk < 1 or capacity < chunk or capacity % config.indexer_compress_ratio != 0:
        raise ValueError(
            "Qwen4-MoE requires positive chunk <= capacity and capacity divisible by "
            f"indexer_compress_ratio ({config.indexer_compress_ratio})"
        )

    bf16 = trt.bfloat16
    fp32 = trt.float32

    def _embed(g: TrtGraph, rows):
        return {
            "hyper": embed_tokens(
                g,
                rows("ids", trt.int32),
                rows("media_mask", trt.int32, 1),
                rows("media_vectors", bf16, config.hidden_size),
                checkpoint,
                config,
            )
        }

    def _head(g: TrtGraph, rows):
        return {"logits": token_logits(g, rows("hyper", bf16, config.hc_hidden_size), checkpoint, config)}

    def _moe(g: TrtGraph, rows, *, batched: bool):
        # The expert stacks are engine inputs: the runtime uploads each layer's stacks to the GPU
        # once and binds them before the call, so one pair of engines serves every layer.
        top_k = config.num_experts_per_tok
        gate_up = g.n.add_input(
            "gate_up_proj",
            bf16,
            (config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size),
        )
        down = g.n.add_input(
            "down_proj", bf16, (config.num_experts, config.hidden_size, config.moe_intermediate_size)
        )
        skip = rows("skip", bf16, config.hc_hidden_size)
        inject = rows("inject", bf16, config.hc_count)
        shared = rows("shared", fp32, config.hidden_size)
        weights = rows("weights", bf16, top_k)
        selected = rows("selected", trt.int32, top_k)
        tokens = rows("tokens", bf16, config.hidden_size)
        experts = routed_experts(g, tokens, selected, gate_up, down, config, batched=batched)
        return {"hyper_out": combine_experts(g, skip, inject, shared, weights, experts, config)}

    from .native_kernels import gdn_kernels_available

    resolved_byok_gdn = gdn_kernels_available() if use_byok_gdn is None else bool(use_byok_gdn)
    use_dual_profile = chunk > 1
    full_attn_chunk = min(chunk, 16)
    _build_and_write_plan(
        writer, "embed.plan", chunk, _embed, dual_profile=use_dual_profile, verbose=verbose
    )
    _build_and_write_plan(writer, "head.plan", chunk, _head, max_rows_override=1, verbose=verbose)
    # One decode row gathers its selected experts; prompt chunks run every expert as batched GEMMs.
    _build_and_write_plan(
        writer,
        "moe.decode.plan",
        1,
        lambda g, rows: _moe(g, rows, batched=False),
        verbose=verbose,
    )
    if chunk > 1:
        _build_and_write_plan(
            writer,
            "moe.prefill.plan",
            chunk,
            lambda g, rows: _moe(g, rows, batched=True),
            min_rows=2,
            verbose=verbose,
        )

    if config.ple_layer_ids:
        write_ngram_table(checkpoint, config, writer)

    hist_lin = config.linear_conv_kernel_dim - 1
    for layer_idx in range(config.num_hidden_layers):
        is_linear = config.layer_types[layer_idx] == "linear_attention"
        layer_chunk = chunk if is_linear else full_attn_chunk

        def _layer(g: TrtGraph, rows, idx: int = layer_idx, max_rows: int = layer_chunk):
            state: dict[str, trt.ITensor] = {}
            if idx + 1 in config.ple_layer_ids:
                state["lexical_embeddings"] = rows("lexical_embeddings", bf16, config.ple_embed_dim)
                state["lexical_history"] = g.n.add_input(
                    "lexical_history", bf16, (config.ple_conv_state_len, config.hc_hidden_size)
                )
            if config.layer_types[idx] == "linear_attention":
                state["history"] = g.n.add_input(
                    "history", bf16, (hist_lin, config.linear_conv_dim)
                )
                state["state"] = g.n.add_input(
                    "state",
                    fp32,
                    (
                        config.linear_num_value_heads,
                        config.linear_key_head_dim,
                        config.linear_value_head_dim,
                    ),
                )
            else:
                state["position"] = rows("position", trt.int32)
                state["rotary"] = g.n.add_input("rotary", fp32, (capacity, config.rotary_dim))
                state["key"] = g.n.add_input(
                    "key", bf16, (capacity, config.num_key_value_heads, config.head_dim)
                )
                state["value"] = g.n.add_input(
                    "value", bf16, (capacity, config.num_key_value_heads, config.head_dim)
                )
                state["index_key"] = g.n.add_input(
                    "index_key", bf16, (capacity, config.indexer_head_dim)
                )
            return decoder_layer(
                g,
                rows("hyper", bf16, config.hc_hidden_size),
                state,
                checkpoint,
                config,
                idx,
                max_rows,
                use_byok_gdn=resolved_byok_gdn,
            )

        _build_and_write_plan(
            writer,
            f"layer.{layer_idx}.plan",
            chunk,
            _layer,
            max_rows_override=None if is_linear else full_attn_chunk,
            opt_rows_override=None if is_linear else 1,
            dual_profile=use_dual_profile if is_linear else False,
            verbose=verbose,
        )
        write_layer_expert_stacks(checkpoint, writer, layer_idx, config)

    writer.add_json(
        "decoder_layout.json",
        {
            "format": 2,
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "hc_count": config.hc_count,
            "num_experts": config.num_experts,
            "num_experts_per_tok": config.num_experts_per_tok,
            "moe_intermediate_size": config.moe_intermediate_size,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "rotary_dim": config.rotary_dim,
            "rope_theta": config.rope_theta,
            "mrope_section": list(config.mrope_section),
            "indexer_head_dim": config.indexer_head_dim,
            "indexer_compress_ratio": config.indexer_compress_ratio,
            "linear_conv_kernel_dim": config.linear_conv_kernel_dim,
            "linear_conv_dim": config.linear_conv_dim,
            "linear_num_value_heads": config.linear_num_value_heads,
            "linear_key_head_dim": config.linear_key_head_dim,
            "linear_value_head_dim": config.linear_value_head_dim,
            "ple_layer_ids": list(config.ple_layer_ids),
            "ple_embed_dim": config.ple_embed_dim,
            "ple_conv_state_len": config.ple_conv_state_len,
            "ngram_eos": config.ngram_eos_token_id,
            "max_chunk": chunk,
            "full_attention_max_chunk": full_attn_chunk,
            "dual_profile": use_dual_profile,
            "byok_gdn": resolved_byok_gdn,
            "capacity": capacity,
            "layers": list(config.layer_types),
        },
    )
