# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One Euler step of Pi 0, including the state token and action/time MLP."""

import math

import numpy as np
import tensorrt as trt

from . import graph
from .prefix import DEPTH, HEAD_DIM, HEADS, RMS_EPS, ROPE_THETA


WIDTH = 1024
_ROOT = "gemma_expert.model."


def _time_table(steps):
    fraction = np.linspace(0.0, 1.0, WIDTH // 2, dtype=np.float64)
    period = 0.004 * (4.0 / 0.004) ** fraction
    times = (1.0 - np.arange(steps, dtype=np.float64) / steps).astype(np.float32)
    angles = times[:, None] * (2.0 * math.pi / period)[None, :]
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1).astype(np.float32)


def _suffix_bias(network, prefix_bias, prefix_len, steps):
    # The state can see the prefix and itself. Actions can see the prefix, the
    # state, and every other action. Prefix tokens cannot see the suffix.
    shared = graph.add(
        network,
        graph.shuffle(network, prefix_bias, reshape=(1, prefix_len)),
        graph.const(network, np.zeros((steps + 1, 1), dtype=np.float32)),
    )
    suffix = np.zeros((steps + 1, steps + 1), dtype=np.float32)
    suffix[0, 1:] = graph.ATTENTION_MASK_VALUE
    return graph.concat(network, [shared, graph.const(network, suffix)], 1)


def build_denoise(network, weights, cfg, dtype=trt.float32):
    prefix_len = cfg.prefix_tokens
    steps = cfg.chunk_size
    action_dim = cfg.max_action_dim
    length = steps + 1
    x_t = network.add_input("x_t", trt.float32, (steps, action_dim))
    state = network.add_input("state", trt.float32, (1, cfg.max_state_dim))
    index = network.add_input("step_index", trt.int32, (1,))
    offset = network.add_input("position_offset", trt.int32, (1,))
    prefix_bias = network.add_input("prefix_bias", trt.float32, (prefix_len,))
    k_cache = network.add_input("k_cache", trt.float32, (DEPTH, prefix_len, HEAD_DIM))
    v_cache = network.add_input("v_cache", trt.float32, (DEPTH, prefix_len, HEAD_DIM))

    def project(x, name, *, bias=False):
        return graph.linear(
            network, x, weights[name + ".weight"], weights[name + ".bias"] if bias else None, dtype=dtype)

    time_rows = graph.const(network, _time_table(cfg.num_inference_steps))
    time = network.add_gather(time_rows, index, 0).get_output(0)
    time = graph.add(
        network, time,
        graph.const(network, np.zeros((steps, 1), dtype=np.float32)),
    )
    actions = project(x_t, "action_in_proj", bias=True)
    fused = graph.concat(network, [actions, time], 1)
    fused = graph.silu(network, project(fused, "action_time_mlp_in", bias=True))
    actions = project(fused, "action_time_mlp_out", bias=True)
    state_token = project(state, "state_proj", bias=True)
    h = graph.concat(network, [state_token, actions], 0)

    positions = graph.add(network, graph.const_int32(network, np.arange(length)), offset)
    cos, sin = graph.rope_tables(network, positions, HEAD_DIM, ROPE_THETA)
    bias = _suffix_bias(network, prefix_bias, prefix_len, steps)
    for layer in range(DEPTH):
        p = f"{_ROOT}layers.{layer}."
        norm = graph.gemma_rms_norm(network, h, weights[p + "input_layernorm.weight"], RMS_EPS)
        q = graph.apply_rope(network, project(norm, p + "self_attn.q_proj"), cos, sin, HEADS, HEAD_DIM)
        k = graph.apply_rope(network, project(norm, p + "self_attn.k_proj"), cos, sin, 1, HEAD_DIM)
        v = project(norm, p + "self_attn.v_proj")
        start = (layer, 0, 0)
        shape = (1, prefix_len, HEAD_DIM)
        prefix_k = graph.shuffle(network, graph.slice_static(network, k_cache, start, shape), reshape=shape[1:])
        prefix_v = graph.shuffle(network, graph.slice_static(network, v_cache, start, shape), reshape=shape[1:])
        keys = graph.concat(network, [prefix_k, k], 0)
        values = graph.concat(network, [prefix_v, v], 0)
        context = graph.attention_mqa(
            network, q, keys, values, bias, heads=HEADS, head_dim=HEAD_DIM, dtype=dtype)
        out = project(context, p + "self_attn.o_proj")
        h = graph.add(network, h, out)
        norm = graph.gemma_rms_norm(network, h, weights[p + "post_attention_layernorm.weight"], RMS_EPS)
        gate = graph.gelu_tanh(network, project(norm, p + "mlp.gate_proj"))
        h = graph.add(network, h, project(graph.mul(network, gate, project(norm, p + "mlp.up_proj")),
                                        p + "mlp.down_proj"))

    h = graph.gemma_rms_norm(network, h, weights[_ROOT + "norm.weight"], RMS_EPS)
    actions = graph.slice_static(network, h, (1, 0), (steps, WIDTH))
    velocity = project(actions, "action_out_proj", bias=True)
    update = graph.mul(network, velocity, graph.scalar(network, -1.0 / cfg.num_inference_steps, 2))
    x_next = graph.add(network, x_t, update)
    x_next.name = "x_next"
    network.mark_output(x_next)
