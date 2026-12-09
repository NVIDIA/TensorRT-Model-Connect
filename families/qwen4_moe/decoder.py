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
from .moe import combine_experts, route_experts, routed_expert, write_layer_experts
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
    return project_logits(g, last, checkpoint, config)


def project_logits(g, last, checkpoint, config):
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
    *, capture_next_mix=False,
) -> dict[str, trt.ITensor]:
    """Compose one Qwen4-MoE decoder layer up to MoE routing (experts run via expert.plan)."""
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

    captured = {} if capture_next_mix else None
    kind = config.layer_types[layer_idx]
    if kind == "linear_attention":
        hyper, (updated["new_history"], updated["new_state"]) = delta_attention_sublayer(
            g, hyper, state["history"], state["state"], checkpoint, layer_idx, config, max_chunk, captured
        )
    elif kind == "full_attention":
        past = (state["key"], state["value"], state["index_key"])
        hyper, (new_k_rows, new_v_rows, new_ik_rows) = sparse_attention_sublayer(
            g, hyper, state["position"], state["rotary"], past, checkpoint, layer_idx, config, captured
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
        **(captured or {}),
        **updated,
    }


def _build_and_write_plan(
    writer,
    section: str,
    chunk: int,
    define,
    *,
    max_rows_override: int | None = None,
    dtype: trt.DataType = trt.bfloat16,
    verbose: bool = False,
) -> None:
    max_rows = chunk if max_rows_override is None else max_rows_override
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    profile = builder.create_optimization_profile()
    g = TrtGraph(network, dtype)

    def _rows(name: str, dtype: trt.DataType, *tail: int) -> trt.ITensor:
        tensor = network.add_input(name, dtype, (-1, *tail))
        tensor.set_dimension_name(0, "token_rows")
        profile.set_shape(name, (1, *tail), (min(4, max_rows), *tail), (max_rows, *tail))
        return tensor

    for name, tensor in define(g, _rows).items():
        tensor.name = name
        network.mark_output(tensor)

    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = 3
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build Qwen4-MoE stage {section}")
    with writer.open_section(section) as sink:
        sink.write(memoryview(plan))
    del plan
    gc.collect()


def write_layer_plan(checkpoint, writer, config, layer_idx, chunk, capacity, section, *, verbose=False, capture_next_mix=False):
    """Build a decoder layer against its supplied checkpoint namespace."""
    dtype = trt.float16 if checkpoint.weight_dtype == np.float16 else trt.bfloat16
    fp32 = trt.float32
    hist_lin = config.linear_conv_kernel_dim - 1
    def _layer(g: TrtGraph, rows, idx: int = layer_idx):
        state: dict[str, trt.ITensor] = {}
        if idx + 1 in config.ple_layer_ids:
            state["lexical_embeddings"] = rows("lexical_embeddings", dtype, config.ple_embed_dim)
            state["lexical_history"] = g.n.add_input(
                "lexical_history", dtype, (config.ple_conv_state_len, config.hc_hidden_size)
            )
        if config.layer_types[idx] == "linear_attention":
            state["history"] = g.n.add_input(
                "history", dtype, (hist_lin, config.linear_conv_dim)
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
                "key", dtype, (capacity, config.num_key_value_heads, config.head_dim)
            )
            state["value"] = g.n.add_input(
                "value", dtype, (capacity, config.num_key_value_heads, config.head_dim)
            )
            state["index_key"] = g.n.add_input(
                "index_key", dtype, (capacity, config.indexer_head_dim)
            )
        return decoder_layer(
            g, rows("hyper", dtype, config.hc_hidden_size), state, checkpoint, config, idx, chunk,
            capture_next_mix=capture_next_mix,
        )

    _build_and_write_plan(writer, section, chunk, _layer, verbose=verbose, dtype=dtype)


def write_language_decoder(
    checkpoint: SafetensorsCheckpoint,
    writer,
    config: Qwen4MoeTextConfig,
    *,
    chunk: int,
    capacity: int,
    verbose: bool = False,
    mixed_nvfp4: bool = False,
    mtp_seq_len: int | None = None,
    draft=None,
    verify_policy=(1, 8),
) -> None:
    """Build and serialize all language decoder TRT plans, PLE table, and routed experts."""
    if chunk < 1 or capacity < chunk or capacity % config.indexer_compress_ratio != 0:
        raise ValueError(
            "Qwen4-MoE requires positive chunk <= capacity and capacity divisible by "
            f"indexer_compress_ratio ({config.indexer_compress_ratio})"
        )

    dtype = trt.float16 if checkpoint.weight_dtype == np.float16 else trt.bfloat16
    fp32 = trt.float32

    def _embed(g: TrtGraph, rows):
        return {
            "hyper": embed_tokens(
                g,
                rows("ids", trt.int32),
                rows("media_mask", trt.int32, 1),
                rows("media_vectors", dtype, config.hidden_size),
                checkpoint,
                config,
            )
        }

    def _collapse(g: TrtGraph, rows):
        return {"mixed": collapse_residual(g, rows("hyper", dtype, config.hc_hidden_size), checkpoint, config)}

    def _head(g: TrtGraph, rows):
        if mtp_seq_len is not None or draft is not None:
            return {"logits": project_logits(g, rows("mixed", dtype, config.hidden_size), checkpoint, config)}
        return {"logits": token_logits(g, rows("hyper", dtype, config.hc_hidden_size), checkpoint, config)}

    def _expert(g: TrtGraph, rows):
        tokens = rows("tokens", dtype, config.hidden_size)
        if mixed_nvfp4:
            from .mixed_experts import routed_expert as mixed_expert

            return {"result": mixed_expert(g.n, tokens, config)}
        return {"result": routed_expert(g, tokens, config)}

    def _combine(g: TrtGraph, rows):
        return {
            "hyper_out": combine_experts(
                g,
                rows("skip", dtype, config.hc_hidden_size),
                rows("inject", dtype, config.hc_count),
                rows("shared", fp32, config.hidden_size),
                rows("weights", dtype, config.num_experts_per_tok),
                rows("experts", dtype, config.num_experts_per_tok, config.hidden_size),
                config,
            )
        }

    _build_and_write_plan(writer, "embed.plan", chunk, _embed, verbose=verbose, dtype=dtype)
    if mtp_seq_len is not None or draft is not None:
        _build_and_write_plan(writer, "base.collapse.plan", chunk, _collapse, max_rows_override=1, verbose=verbose, dtype=dtype)
    _build_and_write_plan(writer, "head.plan", chunk, _head, max_rows_override=1, verbose=verbose, dtype=dtype)
    _build_and_write_plan(writer, "expert.plan", chunk, _expert, verbose=verbose, dtype=dtype)
    _build_and_write_plan(writer, "combine.plan", chunk, _combine, verbose=verbose, dtype=dtype)

    if config.ple_layer_ids:
        write_ngram_table(checkpoint, config, writer)

    for layer_idx in range(config.num_hidden_layers):
        write_layer_plan(
            checkpoint, writer, config, layer_idx, chunk, capacity, f"layer.{layer_idx}.plan",
            verbose=verbose, capture_next_mix=draft is not None and layer_idx - 1 in draft.feature_layers,
        )
        if mixed_nvfp4:
            from .mixed_weights import write_expert

            for expert in range(config.num_experts):
                write_expert(checkpoint, writer, layer_idx, expert, config)
        else:
            write_layer_experts(checkpoint, writer, layer_idx, config)

    writer.add_json(
        "decoder_layout.json",
        {
            "format": 1,
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "hc_count": config.hc_count,
            "mixed_nvfp4": mixed_nvfp4,
            **({"dflash": {"tap_layers": list(draft.feature_layers), "mask_id": draft.mask_token,
                           "window": draft.window, "query_rows": draft.query_rows,
                           "draft_top_k": verify_policy[0], "verify_nodes": verify_policy[1],
                           "causal": True, "tap_mode": "next_mix"}} if draft is not None else {}),
            **({"mtp_seq_len": mtp_seq_len} if mtp_seq_len is not None else {}),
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
            "capacity": capacity,
            "layers": list(config.layer_types),
        },
    )
