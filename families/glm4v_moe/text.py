# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned partial multimodal rotary attention and sigmoid MoE."""

import ml_dtypes
import numpy as np
import tensorrt as trt


def _scale(g, layer, kind):
    return None if g.quant is None else g.quant.input_scale(layer, kind)


def moe(g, x, p, c, debug=False, layer=None):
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

    def projection(value, name, scale):
        stack = np.stack(
            [
                g.weight(p + f".experts.{i}.{name}.weight", ml_dtypes.bfloat16)
                for i in range(experts)
            ]
        )
        if scale is None:
            return g.matmul(value, g.constant(stack), transpose=True)
        weight = g.quant.weight(g.n, stack, trt.bfloat16)
        return g.matmul(value, weight, transpose=True)

    gate_up_scale = _scale(g, layer, "gate_up")
    down_scale = _scale(g, layer, "experts_down")
    x_in = g.fp8_input(x, gate_up_scale)
    # Keep weights expert-major. Gather activations so each token does not
    # materialize a copy of the full matrices for its selected experts.
    gate = projection(x_in, "gate_proj", gate_up_scale)
    up = projection(x_in, "up_proj", gate_up_scale)
    outputs = projection(g.fp8_input(g.mul(g.silu(gate), up), down_scale), "down_proj", down_scale)
    by_token = g.transpose(outputs, (1, 0, 2))
    gather = g.n.add_gather_v2(
        by_token, g.reshape(indices, (-1, topk, 1)), trt.GatherMode.ND
    )
    gather.num_elementwise_dims = 1
    selected = g.reshape(gather.get_output(0), (-1, topk, 1, hidden))
    # The selected original grouped backend multiplies and reduces in FP32.
    value = g.mul(g.cast(selected, trt.float32), g.reshape(weights, (-1, topk, 1, 1)))
    out = g.n.add_reduce(value, trt.ReduceOperation.SUM, 2, False).get_output(0)
    if debug:
        g.output(out, "routed_sum")
    out = g.reshape(g.cast(out, trt.bfloat16), (1, -1, hidden))
    shared_scales = (gate_up_scale, _scale(g, layer, "down"))
    quantized_input = x_in if gate_up_scale is not None else None
    return g.add(out, g.mlp(x, p + ".shared_experts", shared_scales, quantized_input))


def rope(g, value, positions, c):
    import torch

    dim = c["head_dim"]
    heads = value.shape[-1] // dim
    rotary = int(dim * c["partial_rotary_factor"])
    inverse = (1 / (c["rope_theta"] ** (torch.arange(0, rotary, 2).float() / rotary))).numpy()
    offset, parts = 0, []
    for axis, length in enumerate(c["rope_scaling"]["mrope_section"]):
        pos = g.reshape(g.cast(g.take(positions, [axis], 0), trt.float32), (1, -1, 1, 1))
        parts.append(g.mul(pos, g.constant(inverse[offset : offset + length].reshape(1, 1, 1, -1))))
        offset += length
    if offset != rotary // 2:
        raise ValueError("glm4v_moe rotary sections do not cover the active head")
    angles = g.cat(parts, 3)
    angles = g.cat([angles, angles], 3)
    cos = g.cast(g.n.add_unary(angles, trt.UnaryOperation.COS).get_output(0), trt.bfloat16)
    sin = g.cast(g.n.add_unary(angles, trt.UnaryOperation.SIN).get_output(0), trt.bfloat16)
    value = g.reshape(value, (1, -1, heads, dim))
    active = g.take(value, np.arange(rotary), 3)
    turned = g.cat(
        [
            g.mul(g.take(active, np.arange(rotary // 2, rotary), 3), -1),
            g.take(active, np.arange(rotary // 2), 3),
        ],
        3,
    )
    active = g.add(g.mul(active, cos), g.mul(turned, sin))
    if rotary != dim:
        active = g.cat([active, g.take(value, np.arange(rotary, dim), 3)], 3)
    return g.reshape(active, (1, -1, heads * dim))


def decoder(g, config, layer, debug=False):
    c = config["text_config"]
    hidden, heads, kv, dim = (
        c["hidden_size"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
    )
    x = g.n.add_input("hidden", trt.bfloat16, (1, -1, hidden))
    positions = g.n.add_input("positions", trt.int32, (3, -1))
    mask = g.n.add_input("attention_bias", trt.bfloat16, (1, 1, -1, -1))
    p = f"model.language_model.layers.{layer}"
    normal = g.rms(x, p + ".input_layernorm", c["rms_norm_eps"])
    qkv_scale = _scale(g, layer, "qkv")
    normal_in = g.fp8_input(normal, qkv_scale)

    def qkv(name):
        return g.fp8_linear(
            normal, p + ".self_attn." + name + "_proj", qkv_scale, c["attention_bias"], normal_in
        )

    q, k = [rope(g, qkv(name), positions, c) for name in ("q", "k")]
    v = qkv("v")
    attention = g.fp8_linear(
        g.attention(q, k, v, heads, kv, dim, mask), p + ".self_attn.o_proj", _scale(g, layer, "o")
    )
    x = g.add(x, attention)
    if debug:
        g.output(x, "after_attention")
    normal = g.rms(x, p + ".post_attention_layernorm", c["rms_norm_eps"])
    out = (
        g.mlp(normal, p + ".mlp", (_scale(g, layer, "gate_up"), _scale(g, layer, "down")))
        if layer < c["first_k_dense_replace"]
        else moe(g, normal, p + ".mlp", c, debug, layer)
    )
    g.output(g.add(x, out), "next_hidden")


def embedding(g, config, image_latents=64):
    c = config["text_config"]
    ids = g.n.add_input("input_ids", trt.int32, (1, -1))
    indices = g.n.add_input("image_indices", trt.int32, (1, -1))
    features = g.n.add_input("image_features", trt.bfloat16, (1, image_latents, c["hidden_size"]))
    word = g.n.add_gather(
        g.constant(g.weight("model.language_model.embed_tokens.weight", ml_dtypes.bfloat16)), ids, 0
    ).get_output(0)
    image = g.n.add_gather(
        g.reshape(features, (image_latents, c["hidden_size"])), indices, 0
    ).get_output(0)
    mask = g.n.add_elementwise(
        ids, g.constant([[config["image_token_id"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    g.output(g.n.add_select(g.reshape(mask, (1, -1, 1)), image, word).get_output(0), "hidden")


def head(g, config):
    c = config["text_config"]
    x = g.n.add_input("hidden", trt.bfloat16, (1, 1, c["hidden_size"]))
    logits = g.cast(
        g.linear(g.rms(x, "model.language_model.norm", c["rms_norm_eps"]), "lm_head"), trt.float32
    )
    g.output(logits, "logits")
    g.output(g.n.add_topk(logits, trt.TopKOperation.MAX, 1, 4).get_output(1), "token")
