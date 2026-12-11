# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiMo partial RoPE, asymmetric hybrid attention, sinks and quantized experts."""

import ml_dtypes
import numpy as np
import tensorrt as trt


def frequencies(c, sliding):
    import torch

    dim = int(c["head_dim"] * c["partial_rotary_factor"])
    theta = c["swa_rope_theta"] if sliding else c["rope_theta"]
    return (1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))).numpy()


def rope(g, x, positions, c, sliding):
    head_dim = c["head_dim"]
    x = g.reshape(x, (1, -1, x.shape[-1] // head_dim, head_dim))
    inverse = frequencies(c, sliding)
    dim = len(inverse) * 2
    angles = g.mul(
        g.reshape(g.cast(positions, trt.float32), (1, -1, 1, 1)),
        g.constant(inverse.reshape(1, 1, 1, -1)),
    )
    angles = g.cat([angles, angles], 3)
    cos = g.cast(g.n.add_unary(angles, trt.UnaryOperation.COS).get_output(0), x.dtype)
    sin = g.cast(g.n.add_unary(angles, trt.UnaryOperation.SIN).get_output(0), x.dtype)
    first = g.take(x, np.arange(dim), 3)
    rotated = g.cat(
        [
            g.mul(g.take(first, np.arange(dim // 2, dim), 3), -1),
            g.take(first, np.arange(dim // 2), 3),
        ],
        3,
    )
    result = g.add(g.mul(first, cos), g.mul(rotated, sin))
    return g.cat([result, g.take(x, np.arange(dim, head_dim), 3)], 3)


def attention(g, x, positions, mask, p, c, sliding, debug):
    heads, dim, vdim = c["num_attention_heads"], c["head_dim"], c["v_head_dim"]
    kv = c["num_key_value_heads"] * (2 if sliding else 1)
    q = rope(g, g.linear(x, p + ".q_proj"), positions, c, sliding)
    k = rope(g, g.linear(x, p + ".k_proj", rows_per_head=dim), positions, c, sliding)
    v = g.mul(g.reshape(g.linear(x, p + ".v_proj"), (1, -1, kv, vdim)), c["attention_value_scale"])
    q, k, v = [g.transpose(t, (0, 2, 1, 3)) for t in (q, k, v)]
    indices = np.repeat(np.arange(kv), heads // kv)
    k, v = [g.take(t, indices, 1) for t in (k, v)]
    score = g.add(g.mul(g.matmul(q, k, transpose=True), dim**-0.5), mask)
    if sliding:
        sinks = g.constant(
            g.weight(p + ".attention_sink_bias", ml_dtypes.bfloat16).reshape(1, heads, 1, 1)
        )
        # Broadcast the original per-head sink to the dynamic query length.
        sink_column = g.add(g.mul(g.take(score, [0], 3), 0), sinks)
        score = g.cat([score, sink_column], 3)
    maximum = g.n.add_reduce(score, trt.ReduceOperation.MAX, 8, True).get_output(0)
    score = g.binary(score, maximum, trt.ElementWiseOperation.SUB)
    softmax = g.n.add_softmax(g.cast(score, trt.float32))
    softmax.axes = 8
    probabilities = g.cast(softmax.get_output(0), trt.bfloat16)
    if sliding:
        # Keep the original dynamic key length, dropping the appended sink.
        shape = g.n.add_shape(k).get_output(0)
        key_length = g.n.add_gather(shape, g.constant([2], np.int32), 0).get_output(0)
        size = g.cat([g.constant([1, heads], np.int64), key_length, key_length], 0)
        sliced = g.n.add_slice(probabilities, (0, 0, 0, 0), (1, heads, 1, 1), (1, 1, 1, 1))
        sliced.set_input(2, size)
        probabilities = sliced.get_output(0)
    if debug:
        for name, value in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("score", score),
            ("probabilities", probabilities),
        ):
            g.output(value, name)
    value = g.matmul(probabilities, v)
    value = g.reshape(g.transpose(value, (0, 2, 1, 3)), (1, -1, heads * vdim))
    return g.linear(value, p + ".o_proj")


def moe(g, x, p, c, debug=False):
    experts, topk, hidden = c["n_routed_experts"], c["num_experts_per_tok"], c["hidden_size"]
    flat = g.reshape(x, (-1, hidden))
    logits = g.linear(g.cast(flat, trt.float32), p + ".gate")
    scores = g.n.add_activation(logits, trt.ActivationType.SIGMOID).get_output(0)
    biased = g.add(
        scores,
        g.constant(g.weight(p + ".gate.e_score_correction_bias", np.float32).reshape(1, experts)),
    )
    indices = g.n.add_topk(biased, trt.TopKOperation.MAX, topk, 2).get_output(1)
    indices = g.n.add_topk(indices, trt.TopKOperation.MIN, topk, 2).get_output(0)
    gather = g.n.add_gather_v2(scores, indices, trt.GatherMode.ELEMENT)
    gather.axis = 1
    weights = gather.get_output(0)
    total = g.n.add_reduce(weights, trt.ReduceOperation.SUM, 2, True).get_output(0)
    weights = g.div(weights, g.add(total, 1e-20))
    if debug:
        for name, value in (
            ("router_logits", logits),
            ("expert_ids", indices),
            ("expert_weights", weights),
        ):
            g.output(value, name)

    def projection(value, name):
        key = p + ".experts." + name
        if key + ".weight" not in g.w:
            for suffix in ("weight", "weight_scale_inv"):
                g.w[key + "." + suffix] = np.stack(
                    [g.weight(p + f".experts.{i}.{name}." + suffix) for i in range(experts)]
                )
        return g.fp8_linear(value, key, indices)

    features = g.reshape(flat, (-1, 1, 1, hidden))
    gate, up = projection(features, "gate_proj"), projection(features, "up_proj")
    value = projection(g.mul(g.silu(gate), up), "down_proj")
    # FP8Experts rounds routing weights and products to BF16, then sums in FP32.
    value = g.mul(value, g.cast(g.reshape(weights, (-1, topk, 1, 1)), trt.bfloat16))
    out = g.n.add_reduce(g.cast(value, trt.float32), trt.ReduceOperation.SUM, 2, False).get_output(
        0
    )
    return g.reshape(g.cast(out, trt.bfloat16), (1, -1, hidden))


def decoder(g, c, layer, debug=False):
    x = g.n.add_input("hidden", trt.bfloat16, (1, -1, c["hidden_size"]))
    positions = g.n.add_input("positions", trt.int32, (1, -1))
    mask = g.n.add_input("attention_bias", trt.bfloat16, (1, 1, -1, -1))
    p = f"model.layers.{layer}"
    y = g.rms(x, p + ".input_layernorm", c["rms_norm_eps"])
    x = g.add(
        x,
        attention(
            g,
            y,
            positions,
            mask,
            p + ".self_attn",
            c,
            bool(c["hybrid_layer_pattern"][layer]),
            debug,
        ),
    )
    if debug:
        g.output(x, "after_attention")
    y = g.rms(x, p + ".post_attention_layernorm", c["rms_norm_eps"])
    y = moe(g, y, p + ".mlp", c, debug) if c["moe_layer_freq"][layer] else g.mlp(y, p + ".mlp")
    g.output(g.add(x, y), "next_hidden")


def embedding(g, c):
    ids = g.n.add_input("input_ids", trt.int32, (1, -1))
    g.output(
        g.n.add_gather(
            g.constant(g.weight("model.embed_tokens.weight", ml_dtypes.bfloat16)), ids, 0
        ).get_output(0),
        "hidden",
    )


def head(g, c):
    x = g.n.add_input("hidden", trt.bfloat16, (1, 1, c["hidden_size"]))
    logits = g.cast(g.linear(g.rms(x, "model.norm", c["rms_norm_eps"]), "lm_head"), trt.float32)
    g.output(logits, "logits")
    g.output(g.n.add_topk(logits, trt.TopKOperation.MAX, 1, 4).get_output(1), "token")
