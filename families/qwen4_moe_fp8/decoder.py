# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the FP8 language model as fixed one-token TensorRT stages."""

import numpy as np
import tensorrt as trt

from .attention import sparse_attention
from .config import (
    ATTENTION_WIDTH,
    CHANNELS,
    INDEX_WIDTH,
    KV_HEADS,
    LINEAR_TAPS,
    LINEAR_VALUE_HEADS,
    LINEAR_WIDTH,
    PLE_LAYER,
    ROPE_THETA,
    ROPE_WIDTH,
    STREAMS,
    VOCABULARY,
    WIDTH,
)
from .delta import CHANNELS as DELTA_CHANNELS, gated_delta
from .graph import Graph
from .lexical import HISTORY, inject_lexical, write_lexical_table
from .residual import moe, residual_read, residual_write


def _write_plan(checkpoint, writer, name, define, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, checkpoint)
    for label, tensor in define(graph).items():
        tensor.name = label
        network.mark_output(tensor)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build Qwen4 FP8 stage {name}")
    with writer.open_section(f"{name}.plan") as output:
        output.write(plan)


def _embed(graph):
    g = graph
    network = g.network
    ids = network.add_input("ids", trt.int32, (1,))
    media_mask = network.add_input("media_mask", trt.int32, (1, 1))
    media = network.add_input("media_vectors", trt.bfloat16, (1, WIDTH))
    table = g.weight("model.language_model.embed_tokens.weight", (VOCABULARY, WIDTH))
    x = g.gather(table, ids)
    mask = g.elt(media_mask, g.constant(0, np.int32), "GREATER")
    x = g.select(mask, media, x)
    return {"hyper": g.concat([x] * STREAMS, 1)}


def _head(graph, eps):
    hyper = graph.network.add_input("hyper", trt.bfloat16, (1, CHANNELS))
    x, _ = residual_read(
        graph, hyper, "model.language_model.hyper_connection_mixer", eps, inject=False
    )
    return {"logits": graph.linear(x, "lm_head.weight", (VOCABULARY, WIDTH))}


def _layer(graph, config, layer, capacity, lexical_scale):
    g = graph
    network = g.network
    prefix = f"model.language_model.layers.{layer}"
    hyper = network.add_input("hyper", trt.bfloat16, (1, CHANNELS))
    eps = config.rms_norm_eps
    updated = {}
    if layer == PLE_LAYER:
        words = network.add_input("lexical_indices", trt.int32, (1, WIDTH))
        history = network.add_input("lexical_history", trt.bfloat16, (HISTORY, CHANNELS))
        hyper, updated["new_lexical_history"] = inject_lexical(
            g, hyper, words, history, lexical_scale, eps
        )

    hidden, injection = residual_read(g, hyper, f"{prefix}.attn_hyper_connection", eps, inject=True)
    if config.layer_types[layer] == "linear_attention":
        history = network.add_input("history", trt.bfloat16, (LINEAR_TAPS - 1, DELTA_CHANNELS))
        state = network.add_input(
            "state", trt.float32, (LINEAR_VALUE_HEADS, LINEAR_WIDTH, LINEAR_WIDTH)
        )
        value, updated["new_history"], updated["new_state"] = gated_delta(
            g, hidden, history, state, f"{prefix}.linear_attn", eps
        )
    else:
        position = network.add_input("position", trt.int32, (1,))
        rotary = network.add_input("rotary", trt.float32, (capacity, ROPE_WIDTH))
        kv_shape = (capacity, KV_HEADS, ATTENTION_WIDTH)
        k = network.add_input("key", trt.bfloat16, kv_shape)
        v = network.add_input("value", trt.bfloat16, kv_shape)
        ik = network.add_input("index_key", trt.bfloat16, (capacity, INDEX_WIDTH))
        value, updated["new_key"], updated["new_value"], updated["new_index_key"] = (
            sparse_attention(g, hidden, position, rotary, k, v, ik, f"{prefix}.self_attn", eps)
        )
    return {
        "hyper_out": moe(g, residual_write(g, hyper, value, injection), config, layer),
        **updated,
    }


def write_decoder(checkpoint, writer, config, capacity, *, verbose):
    scale = write_lexical_table(checkpoint, writer)
    _write_plan(checkpoint, writer, "embed", _embed, verbose)
    _write_plan(
        checkpoint, writer, "head", lambda graph: _head(graph, config.rms_norm_eps), verbose
    )
    for layer in range(len(config.layer_types)):
        _write_plan(
            checkpoint,
            writer,
            f"layer.{layer}",
            lambda graph: _layer(graph, config, layer, capacity, scale),
            verbose,
        )
    writer.add_json(
        "decoder_layout.json",
        {
            "format": 1,
            "capacity": capacity,
            "layers": list(config.layer_types),
            "rope_theta": ROPE_THETA,
            "ngram_eos": config.eos_token_id,
            "vocab_size": VOCABULARY,
        },
    )
