# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed single-token Zaya decoder with CCA and cross-layer EDA MoE."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16
from .config import HYBRID_SLIDING, RopeConfig, ZayaConfig


EW = trt.ElementWiseOperation
M = trt.MatrixOperation
FP32_EPS = float(np.finfo(np.float32).eps)
INV_SQRT_2 = 1.0 / math.sqrt(2.0)


class Graph:
    def __init__(self, network):
        self.net = network
        self.arrays = []

    def constant(self, array):
        array = np.ascontiguousarray(array)
        self.arrays.append(array)
        weights = (
            trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            if array.dtype == BF16
            else trt.Weights(array)
        )
        return self.net.add_constant(array.shape, weights).get_output(0)

    def scalar(self, value, rank: int, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def binary(self, left, right, op):
        return self.net.add_elementwise(left, right, op).get_output(0)

    def unary(self, tensor, op):
        return self.net.add_unary(tensor, op).get_output(0)

    def reduce(self, tensor, operation, axis: int, keep_dims: bool = True):
        return self.net.add_reduce(tensor, operation, 1 << axis, keep_dims).get_output(0)

    def reshape(self, tensor, shape, transpose=None):
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = trt.Permutation(transpose)
        return layer.get_output(0)

    def slice(self, tensor, start, size, stride=None):
        if stride is None:
            stride = (1,) * len(start)
        return self.net.add_slice(tensor, start, size, stride).get_output(0)

    def concat(self, tensors, axis: int):
        layer = self.net.add_concatenation(list(tensors))
        layer.axis = axis
        return layer.get_output(0)

    def matmul(self, left, right, operation=M.TRANSPOSE):
        return self.net.add_matrix_multiply(
            self.cast(left, trt.float32), M.NONE, self.cast(right, trt.float32), operation
        ).get_output(0)

    def linear(self, tensor, weight, bias=None):
        out = self.matmul(tensor, self.constant(weight))
        if bias is not None:
            bias_t = self.cast(self.constant(bias.reshape(1, -1)), trt.float32)
            out = self.binary(out, bias_t, EW.SUM)
        return out

    def select(self, condition, yes, no):
        return self.net.add_select(condition, yes, no).get_output(0)

    def rms(self, tensor, weight, epsilon: float):
        tensor = self.cast(tensor, trt.float32)
        abs_value = self.unary(tensor, trt.UnaryOperation.ABS)
        peak = self.reduce(abs_value, trt.ReduceOperation.MAX, 1)
        scale = self.binary(peak, self.scalar(math.sqrt(epsilon), 2), EW.MAX)
        scaled = self.binary(tensor, scale, EW.DIV)
        mean_square = self.reduce(self.binary(scaled, scaled, EW.PROD), trt.ReduceOperation.AVG, 1)
        scaled_eps = self.binary(self.binary(self.scalar(epsilon, 2), scale, EW.DIV), scale, EW.DIV)
        inv = self.unary(self.binary(mean_square, scaled_eps, EW.SUM), trt.UnaryOperation.SQRT)
        normalized = self.binary(scaled, inv, EW.DIV)
        gamma = self.cast(self.constant(weight.reshape(1, -1)), trt.float32)
        return self.binary(normalized, gamma, EW.PROD)

    def qk_l2_norm(self, tensor, head_dim: int, epsilon: float = FP32_EPS):
        # Scale by per-head peak before squaring so large inputs never overflow FP32:
        #   scaled = x / max(peak, eps), l2_scaled = sqrt(sum(scaled^2))
        #   x / max(||x||_2, eps) == scaled / max(l2_scaled, 1.0)
        tensor = self.cast(tensor, trt.float32)
        peak = self.reduce(self.unary(tensor, trt.UnaryOperation.ABS), trt.ReduceOperation.MAX, 1)
        scale = self.binary(peak, self.scalar(epsilon, 2), EW.MAX)
        scaled = self.binary(tensor, scale, EW.DIV)
        sum_sq = self.reduce(self.binary(scaled, scaled, EW.PROD), trt.ReduceOperation.SUM, 1)
        denom = self.binary(
            self.unary(sum_sq, trt.UnaryOperation.SQRT), self.scalar(1.0, 2), EW.MAX
        )
        factor = self.binary(self.scalar(math.sqrt(head_dim), 2), denom, EW.DIV)
        return self.binary(scaled, factor, EW.PROD)

    def gelu(self, tensor):
        # Compute 0.5 * (1 + erf(x / sqrt(2))) in [0, 1] first so x * cdf never overflows.
        tensor = self.cast(tensor, trt.float32)
        rank = len(tensor.shape)
        erf_val = self.unary(
            self.binary(tensor, self.scalar(INV_SQRT_2, rank), EW.PROD),
            trt.UnaryOperation.ERF,
        )
        cdf = self.binary(
            self.binary(erf_val, self.scalar(1.0, rank), EW.SUM),
            self.scalar(0.5, rank),
            EW.PROD,
        )
        return self.binary(tensor, cdf, EW.PROD)

    def sigmoid(self, tensor):
        return self.net.add_activation(tensor, trt.ActivationType.SIGMOID).get_output(0)

    def swiglu(self, gate, up):
        return self.binary(self.binary(gate, self.sigmoid(gate), EW.PROD), up, EW.PROD)

    def residual_scale(self, hidden, residual, h_scale, h_bias, r_scale, r_bias):
        hidden = self.cast(hidden, trt.float32)
        residual = self.cast(residual, trt.float32)
        hs = self.cast(self.constant(h_scale.reshape(1, -1)), trt.float32)
        hb = self.cast(self.constant(h_bias.reshape(1, -1)), trt.float32)
        rs = self.cast(self.constant(r_scale.reshape(1, -1)), trt.float32)
        rb = self.cast(self.constant(r_bias.reshape(1, -1)), trt.float32)
        h_term = self.binary(self.binary(hidden, hb, EW.SUM), hs, EW.PROD)
        r_term = self.binary(self.binary(residual, rb, EW.SUM), rs, EW.PROD)
        return self.binary(h_term, r_term, EW.SUM)

    def output(self, name: str, tensor):
        tensor.name = name
        self.net.mark_output(tensor)


def _rope_tables(g: Graph, rope_cfg: RopeConfig, length: int, position):
    dim = rope_cfg.rotary_dim
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.float32(1.0) / np.power(np.float32(rope_cfg.rope_theta), exponents)
    angles = np.arange(length, dtype=np.float32)[:, None] * inv_freq[None, :]
    cos_table = np.cos(angles).astype(np.float32)
    sin_table = np.sin(angles).astype(np.float32)
    return (
        g.net.add_gather(g.constant(cos_table), position, 0).get_output(0),
        g.net.add_gather(g.constant(sin_table), position, 0).get_output(0),
    )


def _apply_partial_rope(g: Graph, tensor, num_heads: int, head_dim: int, rotary_dim: int, tables):
    half = rotary_dim // 2
    cos_h, sin_h = tables
    x1 = g.slice(tensor, (0, 0), (num_heads, half))
    x2 = g.slice(tensor, (0, half), (num_heads, half))
    out1 = g.binary(g.binary(x1, cos_h, EW.PROD), g.binary(x2, sin_h, EW.PROD), EW.SUB)
    out2 = g.binary(g.binary(x2, cos_h, EW.PROD), g.binary(x1, sin_h, EW.PROD), EW.SUM)
    if rotary_dim < head_dim:
        x_pass = g.slice(tensor, (0, rotary_dim), (num_heads, head_dim - rotary_dim))
        return g.concat([out1, out2, x_pass], axis=1)
    return g.concat([out1, out2], axis=1)


def _cca_projection(g: Graph, cfg: ZayaConfig, index: int, weights, x):
    proj = f"model.layers.{index}.self_attn.qkv_proj"
    heads = cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads
    kv_groups = cfg.num_key_value_groups
    head_dim = cfg.head_dim
    conv_ch = cfg.conv_channels
    k_state = cfg.conv_kernel_size

    q_proj = g.linear(x, weights.tensor(f"{proj}.q_proj.weight"))
    k_proj = g.linear(x, weights.tensor(f"{proj}.k_proj.weight"))
    qk_cur = g.concat([q_proj, k_proj], axis=1)

    q_res_3d = g.reshape(q_proj, (kv_heads, kv_groups, head_dim))
    k_res_3d = g.reshape(k_proj, (kv_heads, 1, head_dim))
    q_res_3d = g.binary(g.binary(q_res_3d, k_res_3d, EW.SUM), g.scalar(0.5, 3), EW.PROD)
    k_res = g.reduce(q_res_3d, trt.ReduceOperation.AVG, 1, keep_dims=False)
    q_res = g.reshape(q_res_3d, (heads, head_dim))

    qk_col = g.reshape(qk_cur, (conv_ch, 1))
    if k_state > 0:
        cache_conv = g.net.add_input(f"cache_conv_{index}", trt.float32, (conv_ch, k_state))
        qk_win = g.concat([cache_conv, qk_col], axis=1)
        present_conv = g.slice(qk_win, (0, 1), (conv_ch, k_state))
        g.output(f"present_conv_{index}", present_conv)
    else:
        qk_win = qk_col

    dw_w = g.cast(
        g.constant(
            weights.tensor(f"{proj}.conv_qk_depthwise.weight").reshape(conv_ch, cfg.cca_time0)
        ),
        trt.float32,
    )
    dw_b = g.cast(
        g.constant(weights.tensor(f"{proj}.conv_qk_depthwise.bias").reshape(conv_ch, 1)),
        trt.float32,
    )
    mid_len = cfg.cca_time1
    dw_acc = None
    for tap in range(cfg.cca_time0):
        sl = g.slice(qk_win, (0, tap), (conv_ch, mid_len))
        wt = g.slice(dw_w, (0, tap), (conv_ch, 1))
        term = g.binary(sl, wt, EW.PROD)
        dw_acc = term if dw_acc is None else g.binary(dw_acc, term, EW.SUM)
    dw_out = g.binary(dw_acc, dw_b, EW.SUM)

    num_groups = heads + kv_heads
    gw_w = g.constant(
        weights.tensor(f"{proj}.conv_qk_grouped.weight").reshape(
            num_groups, head_dim, head_dim * mid_len
        )
    )
    gw_b = g.cast(
        g.constant(weights.tensor(f"{proj}.conv_qk_grouped.bias").reshape(num_groups, 1, head_dim)),
        trt.float32,
    )
    mid_flat = g.reshape(dw_out, (num_groups, 1, head_dim * mid_len))
    gw_out = g.reshape(g.binary(g.matmul(mid_flat, gw_w), gw_b, EW.SUM), (num_groups, head_dim))

    q_conv = g.slice(gw_out, (0, 0), (heads, head_dim))
    k_conv = g.slice(gw_out, (heads, 0), (kv_heads, head_dim))
    q = g.binary(q_conv, q_res, EW.SUM)
    k = g.binary(k_conv, k_res, EW.SUM)

    half_kv = cfg.kv_width // 2
    v_cur = g.linear(x, weights.tensor(f"{proj}.v_proj_current.weight"))
    v_del_next = g.linear(x, weights.tensor(f"{proj}.v_proj_delayed.weight"))
    cache_vdel = g.net.add_input(f"cache_vdel_{index}", trt.float32, (1, half_kv))
    present_vdel = g.net.add_identity(v_del_next).get_output(0)
    g.output(f"present_vdel_{index}", present_vdel)
    v = g.concat([v_cur, cache_vdel], axis=1)
    return q, k, v


def _attention(
    g: Graph, cfg: ZayaConfig, index: int, weights, x, length: int, indices, position, tables
):
    attn = f"model.layers.{index}.self_attn"
    layer_type = cfg.layer_types[index]
    rope_cfg = cfg.rope_by_layer_type[layer_type]

    q, k, v = _cca_projection(g, cfg, index, weights, x)

    q = g.qk_l2_norm(q, cfg.head_dim)
    k = g.qk_l2_norm(k, cfg.head_dim)
    temp = g.cast(
        g.constant(weights.tensor(f"{attn}.qk_norm.temp").reshape(cfg.num_key_value_heads, 1)),
        trt.float32,
    )
    k = g.binary(k, temp, EW.PROD)

    q = _apply_partial_rope(
        g, q, cfg.num_attention_heads, cfg.head_dim, rope_cfg.rotary_dim, tables[layer_type]
    )
    k = _apply_partial_rope(
        g, k, cfg.num_key_value_heads, cfg.head_dim, rope_cfg.rotary_dim, tables[layer_type]
    )
    k_flat = g.reshape(k, (1, cfg.kv_width))

    current = g.reshape(g.binary(indices, position, EW.EQUAL), (length, 1))
    valid = g.binary(indices, position, EW.LESS)
    valid = g.binary(valid, g.reshape(current, (length,)), EW.OR)
    if layer_type == HYBRID_SLIDING:
        left_edge = g.binary(position, g.scalar(cfg.sliding_window, 1, np.int32), EW.SUB)
        valid = g.binary(valid, g.binary(indices, left_edge, EW.GREATER), EW.AND)
    mask = g.reshape(valid, (1, 1, 1, length))

    cache = []
    for name, value in (("k", k_flat), ("v", v)):
        old = g.net.add_input(f"cache_{name}_{index}", trt.float32, (length, cfg.kv_width))
        present = g.net.add_identity(value).get_output(0)
        g.output(f"present_{name}_{index}", present)
        filled = g.select(current, value, old)
        if name == "v":
            filled = g.select(g.reshape(valid, (length, 1)), filled, g.scalar(0.0, 2))
        cache.append(
            g.reshape(
                g.reshape(filled, (length, cfg.num_key_value_heads, cfg.head_dim), (1, 0, 2)),
                (cfg.num_key_value_heads, 1, length, cfg.head_dim),
            )
        )

    q_4d = g.reshape(q, (cfg.num_key_value_heads, cfg.num_key_value_groups, 1, cfg.head_dim))
    q_4d = g.binary(q_4d, g.scalar(cfg.head_dim**-0.5, 4), EW.PROD)
    dots = g.matmul(q_4d, cache[0])
    masked = g.select(mask, dots, g.scalar(-np.inf, 4))
    softmax = g.net.add_softmax(masked)
    softmax.axes = 1 << 3
    context = g.matmul(softmax.get_output(0), cache[1], M.NONE)
    return g.linear(
        g.reshape(context, (1, cfg.attention_width)), weights.tensor(f"{attn}.o_proj.weight")
    )


def _moe(g: Graph, cfg: ZayaConfig, index: int, weights, x, prev_router_h):
    gate = f"model.layers.{index}.mlp.gate"
    router_h = g.linear(
        x, weights.tensor(f"{gate}.down_proj.weight"), weights.tensor(f"{gate}.down_proj.bias")
    )
    if index > 0 and prev_router_h is not None:
        r_scale = g.cast(
            g.constant(weights.tensor(f"{gate}.router_states_scale").reshape(1, -1)), trt.float32
        )
        router_h = g.binary(router_h, g.binary(prev_router_h, r_scale, EW.PROD), EW.SUM)

    r = g.rms(router_h, weights.tensor(f"{gate}.router_mlp.norm.weight"), cfg.rms_norm_eps)
    r = g.gelu(
        g.linear(
            r,
            weights.tensor(f"{gate}.router_mlp.fc1.weight"),
            weights.tensor(f"{gate}.router_mlp.fc1.bias"),
        )
    )
    r = g.gelu(
        g.linear(
            r,
            weights.tensor(f"{gate}.router_mlp.fc2.weight"),
            weights.tensor(f"{gate}.router_mlp.fc2.bias"),
        )
    )
    router_logits = g.linear(r, weights.tensor(f"{gate}.router_mlp.out_proj.weight"))
    sm = g.net.add_softmax(router_logits)
    sm.axes = 1 << 1
    router_probs = sm.get_output(0)

    biases = g.cast(
        g.constant(weights.tensor(f"{gate}.balancing_biases").reshape(1, -1)), trt.float32
    )
    biased = g.binary(router_probs, biases, EW.SUM)
    topk = g.net.add_topk(biased, trt.TopKOperation.MAX, 1, 1 << 1)
    raw_idx = g.reshape(topk.get_output(1), (1,))
    prob = g.net.add_gather(router_probs, raw_idx, 1).get_output(0)

    is_skip = g.binary(raw_idx, g.scalar(cfg.num_experts, 1, np.int32), EW.EQUAL)
    safe_idx = g.select(is_skip, g.scalar(0, 1, np.int32), raw_idx)

    inner = cfg.moe_intermediate_size
    hidden = cfg.hidden_size
    gate_up_all = g.constant(weights.tensor(f"model.layers.{index}.mlp.experts.gate_up_proj"))
    down_all = g.constant(weights.tensor(f"model.layers.{index}.mlp.experts.down_proj"))
    gate_up_w = g.reshape(
        g.net.add_gather(gate_up_all, safe_idx, 0).get_output(0), (2 * inner, hidden)
    )
    down_w = g.reshape(g.net.add_gather(down_all, safe_idx, 0).get_output(0), (hidden, inner))

    projected = g.matmul(x, gate_up_w)
    gate_val = g.slice(projected, (0, 0), (1, inner))
    up_val = g.slice(projected, (0, inner), (1, inner))
    expert_out = g.matmul(g.swiglu(gate_val, up_val), down_w)
    weighted = g.binary(expert_out, prob, EW.PROD)
    mlp_out = g.select(g.reshape(is_skip, (1, 1)), g.scalar(0.0, 2), weighted)
    return mlp_out, router_h


def define_network(network, cfg: ZayaConfig, weights, length: int) -> Graph:
    g = Graph(network)
    token = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position_id", trt.int32, (1,))
    indices = g.constant(np.arange(length, dtype=np.int32))
    tables = {
        layer_type: _rope_tables(g, rope_cfg, length, position)
        for layer_type, rope_cfg in cfg.rope_by_layer_type.items()
    }

    embedding = g.constant(weights.tensor("model.embed_tokens.weight"))
    emb = g.cast(network.add_gather(embedding, token, 0).get_output(0), trt.float32)
    in_bias = g.cast(
        g.constant(weights.tensor("model.input_hidden_states_bias").reshape(1, -1)), trt.float32
    )
    in_scale = g.cast(
        g.constant(weights.tensor("model.input_hidden_states_scale").reshape(1, -1)), trt.float32
    )
    residual = g.binary(g.binary(emb, in_bias, EW.SUM), in_scale, EW.PROD)

    prev_router_h = None
    for index in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{index}"
        x = g.rms(residual, weights.tensor(f"{prefix}.input_layernorm.weight"), cfg.rms_norm_eps)
        attn_out = _attention(g, cfg, index, weights, x, length, indices, position, tables)
        residual = g.residual_scale(
            attn_out,
            residual,
            weights.tensor(f"{prefix}.post_attention_residual_scale.hidden_states_scale"),
            weights.tensor(f"{prefix}.post_attention_residual_scale.hidden_states_bias"),
            weights.tensor(f"{prefix}.post_attention_residual_scale.residual_scale"),
            weights.tensor(f"{prefix}.post_attention_residual_scale.residual_bias"),
        )
        x_mlp = g.rms(
            residual, weights.tensor(f"{prefix}.post_attention_layernorm.weight"), cfg.rms_norm_eps
        )
        mlp_out, prev_router_h = _moe(g, cfg, index, weights, x_mlp, prev_router_h)
        residual = g.residual_scale(
            mlp_out,
            residual,
            weights.tensor(f"{prefix}.post_mlp_residual_scale.hidden_states_scale"),
            weights.tensor(f"{prefix}.post_mlp_residual_scale.hidden_states_bias"),
            weights.tensor(f"{prefix}.post_mlp_residual_scale.residual_scale"),
            weights.tensor(f"{prefix}.post_mlp_residual_scale.residual_bias"),
        )

    normalized = g.rms(residual, weights.tensor("model.norm.weight"), cfg.rms_norm_eps)
    logits = g.matmul(normalized, embedding)
    g.output("logits", logits)
    return g
