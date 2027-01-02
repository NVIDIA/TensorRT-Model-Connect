# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YaRN GQA and sigmoid MoE with the original grouped FP32 routed reduction."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt


def yarn(c):
    """Published static YaRN frequencies, evaluated with original FP32 CPU arithmetic."""
    import torch

    dim, base = c["head_dim"], c["rope_theta"]
    params = c["rope_scaling"]
    factor, length = params["factor"], params["original_max_position_embeddings"]
    low = max(math.floor(dim * math.log(length / (32 * 2 * math.pi)) / (2 * math.log(base))), 0)
    high = min(math.ceil(dim * math.log(length / (2 * math.pi)) / (2 * math.log(base))), dim - 1)
    if low == high:
        high += 0.001
    pos = base ** (torch.arange(0, dim, 2).float() / dim)
    extrapolate = 1 - ((torch.arange(dim // 2).float() - low) / (high - low)).clamp(0, 1)
    inverse = (1 / (factor * pos)) * (1 - extrapolate) + (1 / pos) * extrapolate
    return inverse.numpy(), 1 + 0.1 * math.log(factor)


def rope(g, x, positions, c):
    dim = c["head_dim"]
    heads = x.shape[-1] // dim
    x = g.reshape(x, (1, -1, heads, dim))
    inverse, scale = yarn(c)
    angles = g.mul(
        g.reshape(g.cast(positions, trt.float32), (1, -1, 1, 1)),
        g.constant(inverse.reshape(1, 1, 1, -1)),
    )
    angles = g.cat([angles, angles], 3)
    cos = g.cast(g.mul(g.n.add_unary(angles, trt.UnaryOperation.COS).get_output(0), scale), x.dtype)
    sin = g.cast(g.mul(g.n.add_unary(angles, trt.UnaryOperation.SIN).get_output(0), scale), x.dtype)
    rotated = g.cat(
        [
            g.mul(g.take(x, np.arange(dim // 2, dim), 3), -1),
            g.take(x, np.arange(dim // 2), 3),
        ],
        3,
    )
    return g.add(g.mul(x, cos), g.mul(rotated, sin))


def attention(g, x, positions, mask, p, c, debug=False):
    heads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    q, k = [g.linear(x, p + "." + name + "_proj") for name in ("q", "k")]
    if debug:
        g.output(q, "q_projection")
        g.output(k, "k_projection")
    q, k = [rope(g, value, positions, c) for value in (q, k)]
    v = g.reshape(g.linear(x, p + ".v_proj"), (1, -1, kv, dim))
    q, k, v = [g.transpose(t, (0, 2, 1, 3)) for t in (q, k, v)]
    if debug:
        for name, value in (("q", q), ("k", k), ("v", v)):
            g.output(value, name)
    indices = np.repeat(np.arange(kv), heads // kv)
    k, v = [g.take(t, indices, 1) for t in (k, v)]
    score = g.matmul(q, k, transpose=True)
    score = g.cast(g.mul(g.cast(score, trt.float32), dim**-0.5), trt.bfloat16)
    score = g.add(score, mask)
    if debug:
        g.output(score, "score")
    softmax = g.n.add_softmax(g.cast(score, trt.float32))
    softmax.axes = 8
    probabilities = g.cast(softmax.get_output(0), trt.bfloat16)
    if debug:
        g.output(probabilities, "probabilities")
    value = g.matmul(probabilities, v)
    value = g.reshape(g.transpose(value, (0, 2, 1, 3)), (1, -1, heads * dim))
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
    # Keep a deterministic expert order for the FP32 routed reduction.
    indices = g.n.add_topk(indices, trt.TopKOperation.MIN, topk, 2).get_output(0)
    gather = g.n.add_gather_v2(scores, indices, trt.GatherMode.ELEMENT)
    gather.axis = 1
    weights = gather.get_output(0)
    total = g.n.add_reduce(weights, trt.ReduceOperation.SUM, 2, True).get_output(0)
    weights = g.mul(g.div(weights, g.add(total, 1e-20)), c["routed_scaling_factor"])
    if debug:
        g.output(logits, "router_logits")
        g.output(indices, "expert_ids")
        g.output(weights, "expert_weights")

    if g.quantization == "fp8":
        from .quantization import expert_stack, run_time_one

        unit = run_time_one(g, indices)

    def expert_weights(name):
        stack = np.stack(
            [
                g.weight(p + f".experts.{i}.{name}.weight", ml_dtypes.bfloat16)
                for i in range(experts)
            ]
        )
        if g.quantization == "fp8":
            # Weight-only FP8 experts, scales computed from the BF16 checkpoint (quantization.py).
            return expert_stack(g, stack, unit)
        return g.constant(stack), None

    gate_weights, gate_scales = expert_weights("gate_proj")
    up_weights, up_scales = expert_weights("up_proj")
    down_weights, down_scales = expert_weights("down_proj")

    def scaled(value, scales, selected):
        if scales is None:
            return value
        scale = g.reshape(g.n.add_gather(scales, selected, 0).get_output(0), (-1, 1, 1))
        return g.mul(value, scale)

    features = g.reshape(flat, (-1, 1, hidden))
    projections = []
    # Gather one expert slot per token. At 72 tokens the combined gather for
    # all eight slots exceeds TensorRT's per-tensor element limit. Keep the
    # per-slot matmuls 3D (-1, 1, H) x (-1, out, in)^T so Myelin does not
    # misclassify the dynamic-shape MoE subgraph as 4D attention (NVBug 7227495).
    for slot in range(topk):
        selected = g.reshape(g.take(indices, [slot], 1), (-1,))
        gate = g.n.add_gather(gate_weights, selected, 0).get_output(0)
        up = g.n.add_gather(up_weights, selected, 0).get_output(0)
        down = g.n.add_gather(down_weights, selected, 0).get_output(0)
        gate = scaled(g.matmul(features, gate, transpose=True), gate_scales, selected)
        up = scaled(g.matmul(features, up, transpose=True), up_scales, selected)
        activated = g.mul(g.silu(gate), up)
        down = scaled(g.matmul(activated, down, transpose=True), down_scales, selected)
        projections.append(g.reshape(down, (-1, 1, 1, hidden)))
    value = projections[0] if len(projections) == 1 else g.cat(projections, 1)
    # The selected original grouped backend multiplies and reduces in FP32.
    value = g.mul(g.cast(value, trt.float32), g.reshape(weights, (-1, topk, 1, 1)))
    out = g.n.add_reduce(value, trt.ReduceOperation.SUM, 2, False).get_output(0)
    if debug:
        g.output(out, "routed_sum")
    out = g.reshape(g.cast(out, trt.bfloat16), (1, -1, hidden))
    return g.add(out, g.mlp(x, p + ".shared_experts"))


def decoder(g, c, layer, debug=False):
    x = g.n.add_input("hidden", trt.bfloat16, (1, -1, c["hidden_size"]))
    positions = g.n.add_input("positions", trt.int32, (1, -1))
    mask = g.n.add_input("attention_bias", trt.bfloat16, (1, 1, -1, -1))
    p = f"model.layers.{layer}"
    y = g.rms(x, p + ".input_layernorm", c["rms_norm_eps"])
    if debug:
        g.output(y, "input_norm")
    x = g.add(x, attention(g, y, positions, mask, p + ".self_attn", c, debug))
    if debug:
        g.output(x, "after_attention")
    y = g.rms(x, p + ".post_attention_layernorm", c["rms_norm_eps"])
    if debug:
        g.output(y, "post_norm")
    g.output(g.add(x, moe(g, y, p + ".mlp", c, debug)), "next_hidden")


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
