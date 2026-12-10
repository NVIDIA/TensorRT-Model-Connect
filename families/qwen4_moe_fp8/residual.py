# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode one token through the Qwen4 gated residual streams and MoE."""

import numpy as np
import tensorrt as trt

from .config import CHANNELS, EXPERTS, EXPERTS_PER_TOKEN, EXPERT_WIDTH, MIX_RANK, STREAMS, WIDTH
from .experts import routed_experts


def residual_read(graph, hyper, name, eps, *, inject):
    g = graph
    states = g.reshape(hyper, (STREAMS, WIDTH))
    norm = g.reshape(g.f32(g.weight(f"{name}.hc_norm.weight", (CHANNELS,))), (STREAMS, WIDTH))
    normed = g.bf16(g.rms(states, eps, 1, g.elt(g.constant(1, np.float32), norm, "SUM")))
    flat = g.reshape(normed, (1, CHANNELS))
    reciprocal_streams = g.constant(1 / STREAMS, np.float32)
    low = g.linear(flat, f"{name}.input_mix_weight_down.weight", (MIX_RANK, CHANNELS))
    low = g.bf16(g.silu(g.elt(g.f32(g.bf16(low)), reciprocal_streams, "PROD")))
    mix = g.bf16(
        g.sigmoid(g.bf16(g.linear(low, f"{name}.input_mix_weight_up.weight", (CHANNELS, MIX_RANK))))
    )
    mix = g.reshape(g.f32(mix), (STREAMS, WIDTH))
    mixed = g.reduce(g.round_bf16(g.elt(mix, g.f32(normed), "PROD")), "AVG", 0, keepdims=True)
    if not inject:
        return g.bf16(mixed), None
    weight = g.f32(
        g.bf16(g.linear(flat, f"{name}.block_inject_weight.weight", (STREAMS, CHANNELS)))
    )
    weight = g.sigmoid(g.elt(weight, reciprocal_streams, "PROD"))
    injection = g.bf16(g.elt(weight, g.constant(2, np.float32), "PROD"))
    return g.bf16(mixed), g.reshape(injection, (STREAMS, 1))


def residual_write(graph, skip, result, injection):
    g = graph
    update = g.round_bf16(g.elt(g.f32(result), g.f32(injection), "PROD"))
    return g.bf16(g.elt(g.f32(skip), g.reshape(update, (1, CHANNELS)), "SUM"))


def moe(graph, hyper, config, layer):
    g = graph
    prefix = f"model.language_model.layers.{layer}"
    x, inject = residual_read(
        g, hyper, f"{prefix}.mlp_hyper_connection", config.rms_norm_eps, inject=True
    )
    gate = g.f32(g.bf16(g.linear(x, f"{prefix}.mlp.gate.weight", (EXPERTS, WIDTH))))
    softmax = g.network.add_softmax(gate)
    softmax.axes = 1 << 1
    top = g.network.add_topk(
        softmax.get_output(0), trt.TopKOperation.MAX, EXPERTS_PER_TOKEN, 1 << 1
    )
    routing = top.get_output(0)
    if config.norm_topk_prob:
        total = g.reduce(routing, "SUM", 1, keepdims=True)
        routing = g.elt(routing, total, "DIV")
    routed = routed_experts(g, x, top.get_output(1), g.bf16(routing), layer)

    shared = f"{prefix}.mlp.shared_expert"
    up = g.bf16(g.linear(x, f"{shared}.up_proj.weight", (EXPERT_WIDTH, WIDTH)))
    gate = g.bf16(g.linear(x, f"{shared}.gate_proj.weight", (EXPERT_WIDTH, WIDTH)))
    activated = g.round_bf16(g.elt(g.round_bf16(g.silu(gate)), g.f32(up), "PROD"))
    dense = g.linear(activated, f"{shared}.down_proj.weight", (WIDTH, EXPERT_WIDTH))
    shared_weight = g.linear(x, f"{prefix}.mlp.shared_expert_gate.weight", (1, WIDTH))
    shared_weight = g.round_bf16(g.sigmoid(g.round_bf16(shared_weight)))
    dense = g.round_bf16(g.elt(g.round_bf16(dense), shared_weight, "PROD"))
    hidden = g.round_bf16(g.elt(routed, dense, "SUM"))
    return residual_write(g, hyper, hidden, inject)
