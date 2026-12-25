# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic prefix attention, grouped sigmoid routing and dense expert matmuls."""

import numpy as np
import tensorrt as trt


def take(g, x, indices, axis):
    return g.n.add_gather(x, g.constant(indices, np.int32), axis).get_output(0)


def rope(g, x, positions, c):
    heads, dim = x.shape[-1] // c["head_dim"], c["head_dim"]
    rotary = int(dim * c["partial_rotary_factor"])
    x = g.reshape(x, (1, -1, heads, dim))
    import torch

    inverse = (
        1.0 / (c["rope_theta"] ** (torch.arange(0, rotary, 2, dtype=torch.int64).float() / rotary))
    ).numpy()
    position_float = g.n.add_cast(positions, trt.float32).get_output(0)
    angle = g.mul(
        g.reshape(position_float, (1, -1, 1, 1)), g.constant(inverse.reshape(1, 1, 1, -1))
    )
    angle = g.cat([angle, angle], 3)
    cos = g.unary(angle, trt.UnaryOperation.COS)
    sin = g.unary(angle, trt.UnaryOperation.SIN)
    part = take(g, x, np.arange(rotary), 3)
    first, second = [
        take(g, part, np.arange(start, start + rotary // 2), 3) for start in (0, rotary // 2)
    ]
    rotated = g.cat([g.mul(second, -1), first], 3)
    y = g.add(g.mul(part, cos), g.mul(rotated, sin))
    if rotary < dim:
        y = g.cat([y, take(g, x, np.arange(rotary, dim), 3)], 3)
    return g.reshape(y, (1, -1, heads * dim))


def routing(g, x, p, c, debug=False):
    experts, groups = c["num_experts"], c["n_group"]
    flat = g.reshape(x, (-1, c["hidden_size"]))
    logits = g.linear(flat, p + ".gate", False, fp32=True)
    scores = g.activate(logits, trt.ActivationType.SIGMOID)
    biased = g.add(scores, g.constant(g.weight(p + ".gate.expert_bias").reshape(1, experts)))
    view = g.reshape(biased, (-1, groups, experts // groups))
    top2 = g.n.add_topk(view, trt.TopKOperation.MAX, 2, 4).get_output(0)
    summed = g.n.add_reduce(top2, trt.ReduceOperation.SUM, 4, False).get_output(0)
    group_ids = g.n.add_topk(summed, trt.TopKOperation.MAX, c["topk_group"], 2).get_output(1)
    onehot = g.n.add_one_hot(
        group_ids, g.constant([0, 1]), g.reshape(g.constant([groups], np.int32), ()), -1
    ).get_output(0)
    selected = g.n.add_reduce(onehot, trt.ReduceOperation.SUM, 2, False).get_output(0)
    selected = g.reshape(selected, (-1, groups, 1))
    condition = g.n.add_elementwise(
        selected, g.constant([[[0.0]]]), trt.ElementWiseOperation.GREATER
    ).get_output(0)
    filtered = g.n.add_select(
        condition, view, g.constant([[[-np.finfo(np.float32).max]]])
    ).get_output(0)
    indices = g.n.add_topk(
        g.reshape(filtered, (-1, experts)), trt.TopKOperation.MAX, c["num_experts_per_tok"], 2
    ).get_output(1)
    gather = g.n.add_gather_v2(scores, indices, trt.GatherMode.ELEMENT)
    gather.axis = 1
    weights = gather.get_output(0)
    total = g.n.add_reduce(weights, trt.ReduceOperation.SUM, 2, True).get_output(0)
    weights = g.mul(g.div(weights, g.add(total, 1e-20)), c["routed_scaling_factor"])
    if debug:
        g.output(logits, "router_logits")
        g.output(indices, "expert_ids")
        g.output(weights, "expert_weights")
    return flat, indices, weights


def moe(g, x, p, c, debug=False):
    """Routed experts as dense GEMMs over all experts, plus the shared expert.

    Every token runs through every expert and the routing weights (zero for an
    unselected expert) mix the outputs. This reads each expert weight once per
    forward pass instead of gathering a weight copy per token and selected expert.
    """
    flat, indices, weights = routing(g, x, p, c, debug)
    experts = c["num_experts"]
    onehot = g.n.add_one_hot(
        indices, g.constant([0.0, 1.0]), g.reshape(g.constant([experts], np.int32), ()), -1
    ).get_output(0)
    route = g.n.add_reduce(
        g.mul(onehot, g.reshape(weights, (-1, c["num_experts_per_tok"], 1))),
        trt.ReduceOperation.SUM,
        2,
        False,
    ).get_output(0)
    route = g.reshape(g.transpose(route, (1, 0)), (experts, -1, 1))
    feature = g.reshape(flat, (1, -1, c["hidden_size"]))

    layer = int(p.split(".")[2])

    def expert_projection(value, name):
        stack = np.stack(
            [g.weight(p + f".experts.{i}." + name + ".weight") for i in range(experts)]
        )
        if g.quant is None:
            return g.weight_matmul(value, g.weight_constant(stack))
        # FP8 expert stack; the input already went through its static-scale Quantize/Dequantize.
        return g.weight_matmul(value, g.quant.weight(g.n, stack))

    if g.quant is not None:
        feature = g.quant.activation(g.n, feature, layer, "gate_up")
    gate = g.silu(expert_projection(feature, "gate_proj"))
    up = expert_projection(feature, "up_proj")
    hidden = g.mul(gate, up)
    if g.quant is not None:
        hidden = g.quant.activation(g.n, hidden, layer, "down")
    out = expert_projection(hidden, "down_proj")
    out = g.n.add_reduce(g.mul(out, route), trt.ReduceOperation.SUM, 1, False).get_output(0)
    out = g.reshape(out, (1, -1, c["hidden_size"]))
    if c["num_shared_experts"] is not None:
        out = g.add(out, g.mlp(x, p + ".shared_experts"))
    return out


def decoder_layer(g, c, layer, x, positions, mask, debug=False):
    heads, kv, dim = (
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
    )
    p = f"model.layers.{layer}"
    y = g.rms(x, p + ".input_layernorm", c["rms_norm_eps"])
    qkv = g.linear(y, p + ".attention.query_key_value", c["use_qkv_bias"])
    q = take(g, qkv, np.arange(heads * dim), 2)
    k = take(g, qkv, np.arange(heads * dim, (heads + kv) * dim), 2)
    v = take(g, qkv, np.arange((heads + kv) * dim, (heads + 2 * kv) * dim), 2)
    if c["use_qk_norm"]:
        q = g.reshape(
            g.rms(
                g.reshape(q, (1, -1, heads, dim)),
                p + ".attention.query_layernorm",
                c["rms_norm_eps"],
            ),
            (1, -1, heads * dim),
        )
        k = g.reshape(
            g.rms(
                g.reshape(k, (1, -1, kv, dim)), p + ".attention.key_layernorm", c["rms_norm_eps"]
            ),
            (1, -1, kv * dim),
        )
    q, k = rope(g, q, positions, c), rope(g, k, positions, c)
    y = g.attention(q, k, v, heads, kv, dim, mask)
    x = g.add(x, g.linear(y, p + ".attention.dense", c["use_bias"]))
    if debug:
        g.output(x, "after_attention")
    y = g.rms(x, p + ".post_attention_layernorm", c["rms_norm_eps"])
    y = (
        moe(g, y, p + ".mlp", c, debug)
        if layer >= c["first_k_dense_replace"]
        else g.mlp(y, p + ".mlp")
    )
    return g.add(x, y)


def decoder(g, c, layer, debug=False):
    x = g.n.add_input("hidden", trt.float32, (1, -1, c["hidden_size"]))
    positions = g.n.add_input("positions", trt.int32, (1, -1))
    mask = g.n.add_input("attention_bias", trt.float32, (1, 1, -1, -1))
    g.output(decoder_layer(g, c, layer, x, positions, mask, debug), "next_hidden")


def embedding(g, c):
    ids = g.n.add_input("input_ids", trt.int32, (1, -1))
    g.output(
        g.n.add_gather(g.constant(g.weight("model.word_embeddings.weight")), ids, 0).get_output(0),
        "hidden",
    )


def head(g, c):
    x = g.n.add_input("hidden", trt.float32, (1, -1, c["hidden_size"]))
    indices = g.n.add_input("block_indices", trt.int32, (8,))
    x = g.n.add_gather(x, indices, 1).get_output(0)
    logits = g.linear(g.rms(x, "model.norm", c["rms_norm_eps"]), "lm_head", False, fp32=True)
    g.output(logits, "logits")
    softmax = g.n.add_softmax(logits)
    softmax.axes = 4
    top = g.n.add_topk(softmax.get_output(0), trt.TopKOperation.MAX, 1, 4)
    g.output(top.get_output(0), "confidence")
    g.output(top.get_output(1), "tokens")
