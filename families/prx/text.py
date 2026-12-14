# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5Gemma encoder with grouped-query attention and the reference softcap."""

import numpy as np
import tensorrt as trt

from .config import TEXT_WIDTH


def _norm(graph, weights, x, stem, eps):
    raw = weights[f"{stem}.weight"]
    if graph.precision == "bf16":
        # The checkpoint weights are narrowed before evaluating the FP32 (1 + weight) affine.
        import ml_dtypes

        raw = raw.astype(ml_dtypes.bfloat16, copy=False)
    return graph.rms_norm(x, 1.0 + raw.astype(np.float32), eps, scale_in_float32=True)


def _linear(graph, weights, x, stem):
    return graph.linear(x, weights[f"{stem}.weight"])


def _rotate(graph, x, cos, sin):
    batch, heads, length, dim = x.shape
    half = dim // 2
    first = graph.slice(x, (0, 0, 0, 0), (batch, heads, length, half))
    last = graph.slice(x, (0, 0, 0, half), (batch, heads, length, half))
    rotated = graph.concat([graph.unary(last, trt.UnaryOperation.NEG), first], axis=3)
    return graph.add(graph.mul(x, cos), graph.mul(rotated, sin))


def _attention(graph, weights, x, prefix, config, cos, sin, visible):
    _, length, _ = x.shape
    dim = config["head_dim"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    groups = heads // kv_heads

    def project(name, count):
        value = _linear(graph, weights, x, f"{prefix}.{name}_proj")
        return graph.transpose(graph.reshape(value, (1, length, count, dim)), (0, 2, 1, 3))

    q = _rotate(graph, project("q", heads), cos, sin)
    k = _rotate(graph, project("k", kv_heads), cos, sin)
    v = project("v", kv_heads)
    q = graph.reshape(q, (kv_heads, groups, length, dim))
    k = graph.reshape(k, (kv_heads, 1, length, dim))
    v = graph.reshape(v, (kv_heads, 1, length, dim))
    net = graph.network
    mm = trt.MatrixOperation
    logits = net.add_matrix_multiply(
        graph.cast(q, trt.float32), mm.NONE, graph.cast(k, trt.float32), mm.TRANSPOSE
    ).get_output(0)
    logits = graph.mul(logits, graph.scalar(config["query_pre_attn_scalar"] ** -0.5, logits))
    cap = graph.scalar(config["attn_logit_softcapping"], logits)
    logits = graph.mul(graph.activation(graph.div(logits, cap), trt.ActivationType.TANH), cap)
    logits = net.add_select(visible, logits, graph.scalar(-1e9, logits)).get_output(0)
    probabilities = net.add_softmax(logits)
    probabilities.axes = 1 << 3
    context = net.add_matrix_multiply(
        graph.cast(probabilities.get_output(0), graph.dtype), mm.NONE, v, mm.NONE
    ).get_output(0)
    context = graph.reshape(context, (1, heads, length, dim))
    context = graph.reshape(graph.transpose(context, (0, 2, 1, 3)), (1, length, heads * dim))
    return _linear(graph, weights, context, f"{prefix}.o_proj")


def build_encoder(graph, weights, config, length):
    net = graph.network
    ids = net.add_input("input_ids", trt.int32, (1, length))
    mask = net.add_input("attention_mask", trt.int32, (1, length))
    table = graph.constant(weights["embed_tokens.weight"])
    x = net.add_gather(table, ids, 0).get_output(0)
    x = graph.mul(x, graph.scalar(TEXT_WIDTH**0.5, x))

    # This profile's 256 positions all fall within the 4096-token bidirectional sliding window.
    visible = graph.reshape(mask, (1, 1, 1, length))
    zero = graph.constant(np.zeros((1, 1, 1, 1), dtype=np.int32), trt.int32)
    visible = net.add_elementwise(visible, zero, trt.ElementWiseOperation.GREATER).get_output(0)
    head_dim = config["head_dim"]
    theta = config["rope_parameters"]["rope_theta"]
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / head_dim
    angles = np.arange(length, dtype=np.float32)[:, None] * (1.0 / theta**exponents)
    angles = np.concatenate([angles, angles], axis=-1)[None, None]
    cos, sin = (graph.constant(fn(angles)) for fn in (np.cos, np.sin))
    eps = config["rms_norm_eps"]
    for index in range(config["num_hidden_layers"]):
        layer = f"layers.{index}"
        norm = _norm(graph, weights, x, f"{layer}.pre_self_attn_layernorm", eps)
        attn = _attention(graph, weights, norm, f"{layer}.self_attn", config, cos, sin, visible)
        x = graph.add(x, _norm(graph, weights, attn, f"{layer}.post_self_attn_layernorm", eps))
        norm = _norm(graph, weights, x, f"{layer}.pre_feedforward_layernorm", eps)
        gate = graph.gelu_tanh(_linear(graph, weights, norm, f"{layer}.mlp.gate_proj"))
        up = _linear(graph, weights, norm, f"{layer}.mlp.up_proj")
        down = _linear(graph, weights, graph.mul(gate, up), f"{layer}.mlp.down_proj")
        x = graph.add(x, _norm(graph, weights, down, f"{layer}.post_feedforward_layernorm", eps))

    result = graph.cast(_norm(graph, weights, x, "norm", eps), trt.float32)
    result.name = "text_embeddings"
    net.mark_output(result)
