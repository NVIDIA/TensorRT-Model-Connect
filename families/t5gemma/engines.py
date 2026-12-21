# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the encoder and the one-token decoder for T5Gemma."""

import numpy as np
import tensorrt as trt

from .geometry import encoder_window
from .graph import EW, Graph, network_builder


def _visibility(graph, length, capacity):
    keys = graph.constant(np.arange(capacity, dtype=np.int32)[None, None, None, :], np.int32)
    end = graph.reshape(length, (1, 1, 1, 1))
    return keys, graph.binary(keys, end, EW.LESS)


def _normalized(graph, hidden, module, prefix, action, operation):
    pre = graph.rms_norm(hidden, f"{prefix}.pre_{action}_layernorm", module.epsilon)
    post = graph.rms_norm(operation(pre), f"{prefix}.post_{action}_layernorm", module.epsilon)
    return graph.add(hidden, post)


def _self_attention(graph, hidden, module, stem, positions, visible, cache=None):
    query, key, value = graph.linear_group(
        hidden, [f"{stem}.{role}_proj" for role in ("q", "k", "v")]
    )
    query = graph.rotate(query, module.head_dim, positions)
    key = graph.rotate(key, module.head_dim, positions)
    if cache is not None:
        key = cache("k", key)
        value = cache("v", value)
    context = graph.attention(module, query, key, value, visible)
    return graph.linear(context, f"{stem}.o_proj")


def _encoder(graph, config):
    network = graph.network
    module = config.encoder
    slots = config.sequence_length
    ids = network.add_input("input_ids", trt.int32, (slots,))
    length = network.add_input("source_length", trt.int32, (1,))
    table = graph.constant(graph.weight("model.encoder.embed_tokens.weight"))
    hidden = graph.multiply(graph.gather(table, ids), graph.scalar(np.sqrt(module.hidden)))
    positions = graph.position_embeddings(module, slots)
    _, full = _visibility(graph, length, slots)
    local = graph.binary(
        full,
        graph.constant(encoder_window(slots, module.window)[None, None, :, :], np.bool_),
        EW.AND,
    )
    for index, layer in enumerate(module.layers):
        hidden = _encoder_layer(
            graph, hidden, module, index, positions, local if layer == "sliding_attention" else full
        )
    hidden = graph.rms_norm(hidden, "model.encoder.norm", module.epsilon)
    names = [(index, role) for index in range(len(config.decoder.layers)) for role in ("k", "v")]
    stems = [f"model.decoder.layers.{index}.cross_attn.{role}_proj" for index, role in names]
    for (index, role), value in zip(names, graph.linear_group(hidden, stems)):
        graph.output(value, f"cross_{role}_{index}")


def _encoder_layer(graph, hidden, module, index, positions, visible):
    prefix = f"model.encoder.layers.{index}"
    hidden = _normalized(
        graph,
        hidden,
        module,
        prefix,
        "self_attn",
        lambda value: _self_attention(
            graph, value, module, f"{prefix}.self_attn", positions, visible
        ),
    )
    return _normalized(
        graph,
        hidden,
        module,
        prefix,
        "feedforward",
        lambda value: graph.feed_forward(value, f"{prefix}.mlp"),
    )


def _splice_cache(graph, module, capacity, position, index, role, current):
    graph.output(current, f"present_{role}_{index}")
    old = graph.network.add_input(f"cache_{role}_{index}", trt.float32, (capacity, module.kv_width))
    old = graph.cast(old, graph.work)
    slots = graph.constant(np.arange(capacity, dtype=np.int32)[:, None], np.int32)
    same = graph.binary(slots, graph.reshape(position, (1, 1)), EW.EQUAL)
    return graph.network.add_select(same, current, old).get_output(0)


def _cross_attention(graph, module, prefix, index, slots, hidden, visible):
    key = graph.network.add_input(f"cross_k_{index}", trt.float32, (slots, module.kv_width))
    value = graph.network.add_input(f"cross_v_{index}", trt.float32, (slots, module.kv_width))
    key, value = graph.cast(key, graph.work), graph.cast(value, graph.work)
    query = graph.linear(hidden, f"{prefix}.q_proj")
    context = graph.attention(module, query, key, value, visible)
    return graph.linear(context, f"{prefix}.o_proj")


def _decoder_layer(graph, hidden, module, index, slots, position, positions, causal, source):
    prefix = f"model.decoder.layers.{index}"

    def self_attend(value):
        def cache(role, current):
            return _splice_cache(graph, module, slots, position, index, role, current)

        return _self_attention(
            graph, value, module, f"{prefix}.self_attn", positions, causal, cache
        )

    hidden = _normalized(graph, hidden, module, prefix, "self_attn", self_attend)
    hidden = _normalized(
        graph,
        hidden,
        module,
        prefix,
        "cross_attn",
        lambda value: _cross_attention(
            graph, module, f"{prefix}.cross_attn", index, slots, value, source
        ),
    )
    return _normalized(
        graph,
        hidden,
        module,
        prefix,
        "feedforward",
        lambda value: graph.feed_forward(value, f"{prefix}.mlp"),
    )


def _decoder(graph, config):
    network = graph.network
    module = config.decoder
    slots = config.sequence_length
    token = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position", trt.int32, (1,))
    length = network.add_input("source_length", trt.int32, (1,))
    table = graph.constant(graph.weight("model.decoder.embed_tokens.weight"))
    hidden = graph.multiply(graph.gather(table, token), graph.scalar(np.sqrt(module.hidden)))
    positions = graph.position_embeddings(module, slots, position)
    _, source = _visibility(graph, length, slots)
    end = graph.add(position, graph.scalar(1, 1, np.int32))
    keys, full = _visibility(graph, end, slots)
    first_excluded = graph.binary(
        graph.reshape(position, (1, 1, 1, 1)), graph.scalar(module.window, 4, np.int32), EW.SUB
    )
    local = graph.binary(full, graph.binary(keys, first_excluded, EW.GREATER), EW.AND)
    for index, layer in enumerate(module.layers):
        hidden = _decoder_layer(
            graph,
            hidden,
            module,
            index,
            slots,
            position,
            positions,
            local if layer == "sliding_attention" else full,
            source,
        )
    hidden = graph.rms_norm(hidden, "model.decoder.norm", module.epsilon)
    logits = graph.cast(graph.matmul(hidden, table, transpose=True), trt.float32)
    graph.output(graph.softcap(logits, config.logit_cap), "logits")


def write_engine(
    writer, section, config, weights, *, verbose, encoder, precision="fp32", fp8_scales=None
):
    logger, builder, network, options = network_builder(verbose, quantized=bool(fp8_scales))
    graph = Graph(network, weights, precision, fp8_scales)
    make_graph = _encoder if encoder else _decoder
    make_graph(graph, config)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to serialize T5Gemma {section}")
    writer.add_bytes(section, memoryview(plan))
    del logger  # Keep the TensorRT logger alive through serialization.
