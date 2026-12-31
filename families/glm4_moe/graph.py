# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed BF16 GLM-4 MoE per-layer and head TensorRT network builders."""

from __future__ import annotations

import math
import sys

import numpy as np
import tensorrt as trt

from .config import Glm4MoeConfig
from .plan_stream import PlanWriter
from .weights import BF16, LayerWeights, MlpWeights, MoeWeights

WORKSPACE_BYTES = 4 << 30
_MASKED_SCORE = float("-inf")
_EW = trt.ElementWiseOperation
_MM = trt.MatrixOperation


class _Network:
    """Network-building helpers keeping host constants alive until serialization."""

    def __init__(self, network: trt.INetworkDefinition, quant=None) -> None:
        self.network = network
        self.quant = quant
        self._arrays: list[np.ndarray] = []

    def constant(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays.append(array)
        if array.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.network.add_constant(array.shape, weights).get_output(0)

    def scalar(
        self, value: float, rank: int, dtype: np.dtype = np.dtype(np.float32)
    ) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, _EW.PROD)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, _EW.SUM)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(
        self, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
    ) -> trt.ITensor:
        rhs = self.constant(weight)
        out = self.network.add_matrix_multiply(tensor, _MM.NONE, rhs, _MM.TRANSPOSE).get_output(0)
        if bias is not None:
            out = self.add(out, self.constant(bias, (1, bias.shape[0])))
        return out

    def input_scale(self, layer_idx: int, kind: str) -> float | None:
        """The static FP8 input scale of one projection input; None when unquantized."""
        return None if self.quant is None else self.quant.input_scale(layer_idx, kind)

    def fp8_input(self, tensor: trt.ITensor, scale: float | None) -> trt.ITensor:
        """``tensor`` through the static FP8 ``Quantize``/``Dequantize``; as is when unquantized."""
        if self.quant is None or scale is None:
            return tensor
        return self.quant.activation(self.network, tensor, scale)

    def fp8_linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        scale: float | None,
        bias: np.ndarray | None = None,
        quantized_input: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """A linear layer with FP8 weights and input; the BF16 ``linear`` when unquantized.

        ``quantized_input`` reuses the ``Quantize``/``Dequantize`` output of ``tensor`` when
        several projections share an input.
        """
        if self.quant is None or scale is None:
            return self.linear(tensor, weight, bias)
        lhs = quantized_input if quantized_input is not None else self.fp8_input(tensor, scale)
        rhs = self.quant.weight(self.network, weight, trt.bfloat16)
        out = self.network.add_matrix_multiply(lhs, _MM.NONE, rhs, _MM.TRANSPOSE).get_output(0)
        if bias is not None:
            out = self.add(out, self.constant(bias, (1, bias.shape[0])))
        return out

    def swiglu_bf16(self, gate: trt.ITensor, up: trt.ITensor) -> trt.ITensor:
        """``silu(gate) * up`` evaluated in FP32 and rounded once to BF16 (FP8 down input)."""
        g = self.cast(gate, trt.float32)
        sig = self.network.add_activation(g, trt.ActivationType.SIGMOID).get_output(0)
        return self.cast(self.mul(self.mul(g, sig), self.cast(up, trt.float32)), trt.bfloat16)

    def rms_norm(
        self, tensor: trt.ITensor, weight: np.ndarray, eps: float, axis: int
    ) -> trt.ITensor:
        """``weight * (x * rsqrt(mean(x^2) + eps)).to(bf16)`` with overflow-safe FP32 stats."""
        rank = len(tensor.shape)
        x = self.cast(tensor, trt.float32)
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        maximum = self.network.add_reduce(
            absolute, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
        ).get_output(0)
        eps_root = self.scalar(math.sqrt(eps), rank)
        scale = self.binary(maximum, eps_root, _EW.MAX)
        scaled = self.binary(x, scale, _EW.DIV)
        scaled_eps = self.binary(eps_root, scale, _EW.DIV)
        mean = self.network.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        variance = self.add(mean, self.mul(scaled_eps, scaled_eps))
        denom = self.network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.cast(self.binary(scaled, denom, _EW.DIV), trt.bfloat16)
        shape = [1] * rank
        shape[axis] = weight.shape[0]
        gamma = self.constant(weight, tuple(shape))
        return self.mul(normalized, gamma)

    def _swiglu_down_fp32(
        self, gate: trt.ITensor, up: trt.ITensor, down_weight: trt.ITensor, axis: int
    ) -> trt.ITensor:
        """Compute ``(silu(gate) * up) @ down_weight^T`` in FP32 without overflow or underflow."""
        rank = len(gate.shape)
        g = self.cast(gate, trt.float32)
        u = self.cast(up, trt.float32)
        sig = self.network.add_activation(g, trt.ActivationType.SIGMOID).get_output(0)
        g_sig = self.mul(g, sig)
        zero = self.scalar(0.0, rank)
        down_scale = self.scalar(2.0**-70, rank)
        up_scale = self.scalar(2.0**70, rank)

        g_abs = self.network.add_unary(g_sig, trt.UnaryOperation.ABS).get_output(0)
        u_abs = self.network.add_unary(u, trt.UnaryOperation.ABS).get_output(0)

        g_down = self.mul(g_sig, down_scale)
        u_down = self.mul(u, down_scale)
        large_prod_val = self.mul(g_down, u_down)
        large_mask = self.binary(
            self.network.add_unary(large_prod_val, trt.UnaryOperation.ABS).get_output(0),
            self.scalar(2.0**-20, rank),
            _EW.GREATER,
        )

        small_thresh = self.scalar(2.0**-50, rank)
        g_tiny = self.binary(g_abs, small_thresh, _EW.LESS)
        u_tiny = self.binary(u_abs, small_thresh, _EW.LESS)
        small2_mask = self.binary(g_tiny, u_tiny, _EW.AND)
        any_tiny = self.binary(g_tiny, u_tiny, _EW.OR)
        small1_mask = self.binary(
            self.binary(any_tiny, self.binary(large_mask, small2_mask, _EW.OR), _EW.XOR),
            any_tiny,
            _EW.AND,
        )
        special_mask = self.binary(large_mask, any_tiny, _EW.OR)

        down_f32 = self.cast(down_weight, trt.float32)
        small_down = self.mul(down_f32, self.scalar(2.0**-70, len(down_f32.shape)))

        big_input = self.network.add_select(large_mask, large_prod_val, zero).get_output(0)
        big_out = self.network.add_matrix_multiply(
            big_input, _MM.NONE, down_f32, _MM.TRANSPOSE
        ).get_output(0)
        big_out = self.mul(self.mul(big_out, up_scale), up_scale)

        small2_g = self.mul(
            self.network.add_select(small2_mask, g_sig, zero).get_output(0), up_scale
        )
        small2_u = self.mul(self.network.add_select(small2_mask, u, zero).get_output(0), up_scale)
        small2_out = self.network.add_matrix_multiply(
            self.mul(small2_g, small2_u), _MM.NONE, small_down, _MM.TRANSPOSE
        ).get_output(0)
        small2_out = self.mul(small2_out, down_scale)

        s1_g_scaled = self.network.add_select(g_tiny, self.mul(g_sig, up_scale), g_sig).get_output(
            0
        )
        s1_u_scaled = self.network.add_select(u_tiny, self.mul(u, up_scale), u).get_output(0)
        small1_g = self.network.add_select(small1_mask, s1_g_scaled, zero).get_output(0)
        small1_u = self.network.add_select(small1_mask, s1_u_scaled, zero).get_output(0)
        small1_out = self.network.add_matrix_multiply(
            self.mul(small1_g, small1_u), _MM.NONE, small_down, _MM.TRANSPOSE
        ).get_output(0)

        normal_g = self.network.add_select(special_mask, zero, g_sig).get_output(0)
        normal_u = self.network.add_select(special_mask, zero, u).get_output(0)
        normal_out = self.network.add_matrix_multiply(
            self.mul(normal_g, normal_u), _MM.NONE, down_f32, _MM.TRANSPOSE
        ).get_output(0)
        return self.add(self.add(big_out, normal_out), self.add(small1_out, small2_out))


def _split_magnitude_bands(
    net: _Network, tensor: trt.ITensor
) -> tuple[tuple[trt.ITensor, int], ...]:
    """Split an FP32 tensor into (scaled_band, exponent_shift) bands with zero rounding."""
    rank = len(tensor.shape)
    zero = net.scalar(0.0, rank)
    abs_val = net.network.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
    is_big = net.binary(abs_val, net.scalar(2.0**50, rank), _EW.GREATER)
    is_small = net.binary(abs_val, net.scalar(2.0**-50, rank), _EW.LESS)
    is_mid_exclude = net.binary(is_big, is_small, _EW.OR)

    big = net.mul(
        net.network.add_select(is_big, tensor, zero).get_output(0), net.scalar(2.0**-80, rank)
    )
    mid = net.network.add_select(is_mid_exclude, zero, tensor).get_output(0)
    small = net.mul(
        net.network.add_select(is_small, tensor, zero).get_output(0), net.scalar(2.0**80, rank)
    )
    return ((big, 80), (mid, 0), (small, -80))


def _restore_power_of_two(net: _Network, tensor: trt.ITensor, exp: int) -> trt.ITensor:
    if exp == 0:
        return tensor
    rank = len(tensor.shape)
    if exp == 160:
        s = net.scalar(2.0**80, rank)
        return net.mul(net.mul(tensor, s), s)
    if exp == -160:
        s = net.scalar(2.0**-80, rank)
        return net.mul(net.mul(tensor, s), s)
    return net.mul(tensor, net.scalar(2.0**exp, rank))


def _attention_scores(
    net: _Network, query: trt.ITensor, keys: trt.ITensor, head_dim: int
) -> trt.ITensor:
    """Use magnitude-band binary prescaling to preserve FP32 accumulation without overflow or underflow."""
    rank = len(query.shape)
    score_scale = 1.0 / math.sqrt(head_dim)
    query_scale = 2.0 ** math.floor(math.log2(score_scale))
    q_scale = net.constant(np.full((1,) * (rank - 1) + (head_dim,), query_scale, dtype=np.float32))
    q_bands = _split_magnitude_bands(net, net.cast(query, trt.float32))
    k_bands = _split_magnitude_bands(net, net.cast(keys, trt.float32))

    by_exp: dict[int, trt.ITensor] = {}
    for q_band, q_exp in q_bands:
        scaled_q = net.mul(q_band, q_scale)
        for k_band, k_exp in k_bands:
            prod = net.network.add_matrix_multiply(
                scaled_q, _MM.NONE, k_band, _MM.TRANSPOSE
            ).get_output(0)
            exp = q_exp + k_exp
            by_exp[exp] = prod if exp not in by_exp else net.add(by_exp[exp], prod)

    # Combine positive-exponent bands on a common 2^80 scale before final restoration
    # so cross-band cancellations (e.g. 2^100*2^70 + 2^49*(-2^121)) do not form Inf - Inf.
    high_80 = by_exp[80]
    high_160_at_80 = net.mul(by_exp[160], net.scalar(2.0**80, rank))
    high_restored = net.mul(net.add(high_160_at_80, high_80), net.scalar(2.0**80, rank))
    mid_total = by_exp[0]
    low_total = net.add(
        _restore_power_of_two(net, by_exp[-80], -80),
        _restore_power_of_two(net, by_exp[-160], -160),
    )
    total = net.add(net.add(high_restored, mid_total), low_total)
    return net.mul(total, net.scalar(score_scale / query_scale, len(total.shape)))


def _rope(
    net: _Network,
    tensor: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    positions: trt.ITensor,
    rotary_dim: int,
) -> trt.ITensor:
    """Non-interleaved (rotate-half) partial RoPE on the first ``rotary_dim`` channels."""
    layer = net.network.add_rotary_embedding(tensor, cos, sin, False, rotary_dim)
    layer.set_input(3, positions)
    return layer.get_output(0)


def _attention(
    net: _Network,
    config: Glm4MoeConfig,
    layer: LayerWeights,
    normed: trt.ITensor,
    position_id: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    max_cache_length: int,
    *,
    mask_shift: int = 0,
    layer_idx: int = 0,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    groups = heads // kv_heads

    qkv_scale = net.input_scale(layer_idx, "qkv")
    normed_in = net.fp8_input(normed, qkv_scale)
    q = net.fp8_linear(normed, layer.q_proj, qkv_scale, layer.q_bias, normed_in)
    k = net.fp8_linear(normed, layer.k_proj, qkv_scale, layer.k_bias, normed_in)
    v = net.fp8_linear(normed, layer.v_proj, qkv_scale, layer.v_bias, normed_in)

    if config.use_qk_norm:
        assert layer.q_norm is not None and layer.k_norm is not None
        q = net.rms_norm(net.reshape(q, (1, heads, head_dim)), layer.q_norm, config.rms_norm_eps, 2)
        k = net.rms_norm(
            net.reshape(k, (1, kv_heads, head_dim)), layer.k_norm, config.rms_norm_eps, 2
        )

    q_4d = net.reshape(q, (1, heads, 1, head_dim))
    k_4d = net.reshape(k, (1, kv_heads, 1, head_dim))
    v_4d = net.reshape(v, (1, kv_heads, 1, head_dim))

    positions = net.reshape(position_id, (1, 1))
    q_4d = _rope(net, q_4d, cos, sin, positions, config.rotary_dim)
    k_4d = _rope(net, k_4d, cos, sin, positions, config.rotary_dim)

    updates = []
    for cache, rows in ((cache_k, k_4d), (cache_v, v_4d)):
        update = net.network.add_kv_cache_update(cache, rows, position_id, trt.KVCacheMode.LINEAR)
        if update is None:
            raise RuntimeError("TensorRT could not create the GLM-4 MoE KV-cache update")
        updates.append(update.get_output(0))

    indices = net.constant(np.arange(max_cache_length, dtype=np.int32))
    limit = net.add(position_id, net.constant(np.array([1 + mask_shift], dtype=np.int32)))
    valid = net.binary(indices, limit, _EW.LESS)
    active_rows = net.reshape(valid, (1, 1, 1, max_cache_length, 1))
    mask = net.reshape(valid, (1, 1, 1, 1, max_cache_length))

    zero_bf16 = net.cast(net.scalar(0.0, 5), trt.bfloat16)
    keys = net.network.add_select(
        active_rows,
        net.reshape(updates[0], (1, kv_heads, 1, max_cache_length, head_dim)),
        zero_bf16,
    ).get_output(0)
    values = net.network.add_select(
        active_rows,
        net.reshape(updates[1], (1, kv_heads, 1, max_cache_length, head_dim)),
        zero_bf16,
    ).get_output(0)

    grouped_q = net.reshape(q_4d, (1, kv_heads, groups, 1, head_dim))
    scores = _attention_scores(net, grouped_q, keys, head_dim)
    scores = net.network.add_select(mask, scores, net.scalar(_MASKED_SCORE, 5)).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 4
    probabilities = softmax.get_output(0)
    context = net.network.add_matrix_multiply(
        probabilities,
        _MM.NONE,
        net.cast(values, trt.float32),
        _MM.NONE,
    ).get_output(0)
    attended = net.reshape(net.cast(context, trt.bfloat16), (1, config.attention_size))
    o_scale = net.input_scale(layer_idx, "o")
    return net.fp8_linear(attended, layer.o_proj, o_scale), updates[0], updates[1]


def _dense_mlp(
    net: _Network,
    normed: trt.ITensor,
    mlp: MlpWeights,
    scales: tuple[float | None, float | None] = (None, None),
    quantized_input: trt.ITensor | None = None,
) -> trt.ITensor:
    """SwiGLU MLP; ``scales`` are the FP8 gate/up and down input scales, if quantized."""
    gate_up_scale, down_scale = scales
    if gate_up_scale is not None and quantized_input is None:
        quantized_input = net.fp8_input(normed, gate_up_scale)
    gate = net.fp8_linear(normed, mlp.gate_proj, gate_up_scale, None, quantized_input)
    up = net.fp8_linear(normed, mlp.up_proj, gate_up_scale, None, quantized_input)
    if net.quant is None or down_scale is None:
        down = net._swiglu_down_fp32(gate, up, net.constant(mlp.down_proj), axis=1)
        return net.cast(down, trt.bfloat16)
    return net.fp8_linear(net.swiglu_bf16(gate, up), mlp.down_proj, down_scale)


def _route_tokens(
    net: _Network, config: Glm4MoeConfig, normed: trt.ITensor, moe: MoeWeights
) -> tuple[trt.ITensor, trt.ITensor]:
    """FP32 sigmoid router with e_score_correction_bias and optional grouped selection."""
    n_experts = config.n_routed_experts
    top_k = config.num_experts_per_tok
    router_logits = net.network.add_matrix_multiply(
        net.cast(normed, trt.float32),
        _MM.NONE,
        net.cast(net.constant(moe.gate_weight), trt.float32),
        _MM.TRANSPOSE,
    ).get_output(0)
    scores = net.network.add_activation(router_logits, trt.ActivationType.SIGMOID).get_output(0)
    bias = net.constant(moe.e_score_correction_bias, (1, n_experts))
    scores_for_choice = net.add(scores, bias)

    if config.n_group > 1 and config.topk_group < config.n_group:
        epg = n_experts // config.n_group
        grouped = net.reshape(scores_for_choice, (1, config.n_group, epg))
        top2 = net.network.add_topk(grouped, trt.TopKOperation.MAX, 2, 1 << 2).get_output(0)
        group_scores = net.network.add_reduce(
            net.mul(top2, net.scalar(0.5, 3)), trt.ReduceOperation.SUM, 1 << 2, keep_dims=False
        ).get_output(0)
        group_idx = net.network.add_topk(
            group_scores, trt.TopKOperation.MAX, config.topk_group, 1 << 1
        ).get_output(1)
        group_ids = net.constant(np.arange(config.n_group, dtype=np.int32), (1, 1, config.n_group))
        matches = net.binary(
            net.reshape(group_idx, (1, config.topk_group, 1)), group_ids, _EW.EQUAL
        )
        match_i32 = net.network.add_select(
            matches,
            net.scalar(1, 3, np.dtype(np.int32)),
            net.scalar(0, 3, np.dtype(np.int32)),
        ).get_output(0)
        group_hit = net.network.add_reduce(
            match_i32, trt.ReduceOperation.MAX, 1 << 1, keep_dims=False
        ).get_output(0)
        group_mask = net.binary(group_hit, net.scalar(0, 2, np.dtype(np.int32)), _EW.GREATER)
        masked_grouped = net.network.add_select(
            net.reshape(group_mask, (1, config.n_group, 1)), grouped, net.scalar(0.0, 3)
        ).get_output(0)
        scores_for_choice = net.reshape(masked_grouped, (1, n_experts))

    topk_indices = net.reshape(
        net.network.add_topk(scores_for_choice, trt.TopKOperation.MAX, top_k, 1 << 1).get_output(1),
        (top_k,),
    )
    topk_weights = net.network.add_gather(scores, topk_indices, 1).get_output(0)
    if config.norm_topk_prob:
        total = net.network.add_reduce(
            topk_weights, trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
        ).get_output(0)
        denom = net.add(total, net.scalar(1e-20, 2))
        topk_weights = net.binary(topk_weights, denom, _EW.DIV)
    if config.routed_scaling_factor != 1.0:
        topk_weights = net.mul(topk_weights, net.scalar(config.routed_scaling_factor, 2))
    return topk_indices, net.reshape(topk_weights, (top_k, 1, 1))


def _selected_experts(
    net: _Network, stack: trt.ITensor, topk_indices: trt.ITensor, top_k: int
) -> trt.ITensor:
    """The selected experts ``[top_k, out, in]`` of a constant stack, one dynamic slice each."""
    zeros = net.constant(np.zeros(2, dtype=np.int32))
    picks = []
    for index in range(top_k):
        expert = net.network.add_slice(topk_indices, (index,), (1,), (1,)).get_output(0)
        pick = net.network.add_slice(stack, (0, 0, 0), (1, *stack.shape[1:]), (1, 1, 1))
        concat = net.network.add_concatenation([expert, zeros])
        concat.axis = 0
        pick.set_input(1, concat.get_output(0))
        picks.append(pick.get_output(0))
    layer = net.network.add_concatenation(picks)
    layer.axis = 0
    return layer.get_output(0)


def _moe_mlp_fp8(
    net: _Network,
    config: Glm4MoeConfig,
    normed: trt.ITensor,
    moe: MoeWeights,
    layer_idx: int,
) -> trt.ITensor:
    """Routed experts as FP8 GEMMs over the selected FP8 experts, plus the shared expert."""
    top_k = config.num_experts_per_tok
    inter = config.moe_intermediate_size
    hidden = config.hidden_size
    quant = net.quant
    gate_up_scale = net.input_scale(layer_idx, "gate_up")
    down_scale = net.input_scale(layer_idx, "experts_down")

    topk_indices, topk_weights = _route_tokens(net, config, normed, moe)
    normed_in = net.fp8_input(normed, gate_up_scale)
    grid, weight_scale = quant.expert_grid(net.network, moe.experts_gate_up)
    sel_gate_up = quant.dequantize_experts(
        net.network, _selected_experts(net, grid, topk_indices, top_k), weight_scale, trt.bfloat16
    )
    projected = net.network.add_matrix_multiply(
        net.reshape(normed_in, (1, 1, hidden)), _MM.NONE, sel_gate_up, _MM.TRANSPOSE
    ).get_output(0)
    gate = net.network.add_slice(projected, (0, 0, 0), (top_k, 1, inter), (1, 1, 1)).get_output(0)
    up = net.network.add_slice(projected, (0, 0, inter), (top_k, 1, inter), (1, 1, 1)).get_output(0)
    if down_scale is None:
        sel_down = net.network.add_gather(
            net.constant(moe.experts_down), topk_indices, 0
        ).get_output(0)
        expert_out = net._swiglu_down_fp32(gate, up, sel_down, axis=2)
    else:
        grid, weight_scale = quant.expert_grid(net.network, moe.experts_down)
        sel_down = quant.dequantize_experts(
            net.network,
            _selected_experts(net, grid, topk_indices, top_k),
            weight_scale,
            trt.bfloat16,
        )
        expert_out = net.network.add_matrix_multiply(
            net.fp8_input(net.swiglu_bf16(gate, up), down_scale), _MM.NONE, sel_down, _MM.TRANSPOSE
        ).get_output(0)
        expert_out = net.cast(expert_out, trt.float32)
    weighted = net.mul(expert_out, topk_weights)
    routed = net.cast(
        net.network.add_reduce(
            weighted, trt.ReduceOperation.SUM, 1 << 0, keep_dims=False
        ).get_output(0),
        trt.bfloat16,
    )
    if moe.shared_experts is not None:
        scales = (gate_up_scale, net.input_scale(layer_idx, "down"))
        return net.add(routed, _dense_mlp(net, normed, moe.shared_experts, scales, normed_in))
    return routed


def _moe_mlp(
    net: _Network, config: Glm4MoeConfig, normed: trt.ITensor, moe: MoeWeights
) -> trt.ITensor:
    top_k = config.num_experts_per_tok
    inter = config.moe_intermediate_size
    hidden = config.hidden_size

    topk_indices, topk_weights = _route_tokens(net, config, normed, moe)
    sel_gate_up = net.network.add_gather(
        net.constant(moe.experts_gate_up), topk_indices, 0
    ).get_output(0)
    sel_down = net.network.add_gather(net.constant(moe.experts_down), topk_indices, 0).get_output(0)

    projected = net.network.add_matrix_multiply(
        net.reshape(normed, (1, 1, hidden)), _MM.NONE, sel_gate_up, _MM.TRANSPOSE
    ).get_output(0)
    gate = net.network.add_slice(projected, (0, 0, 0), (top_k, 1, inter), (1, 1, 1)).get_output(0)
    up = net.network.add_slice(projected, (0, 0, inter), (top_k, 1, inter), (1, 1, 1)).get_output(0)
    expert_out = net._swiglu_down_fp32(gate, up, sel_down, axis=2)
    weighted = net.mul(expert_out, topk_weights)
    routed = net.cast(
        net.network.add_reduce(
            weighted, trt.ReduceOperation.SUM, 1 << 0, keep_dims=False
        ).get_output(0),
        trt.bfloat16,
    )
    if moe.shared_experts is not None:
        return net.add(routed, _dense_mlp(net, normed, moe.shared_experts))
    return routed


def _make_builder(
    verbose: bool, quantized: bool = False
) -> tuple[trt.Builder, trt.INetworkDefinition, trt.IBuilderConfig]:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 1
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    if quantized:
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    return builder, network, builder_config


def build_layer_engine(
    config: Glm4MoeConfig,
    layer_idx: int,
    layer_weights: LayerWeights,
    cos_bf16: np.ndarray,
    sin_bf16: np.ndarray,
    *,
    max_cache_length: int,
    verbose: bool,
    section=None,
    _mask_shift: int = 0,
    quant=None,
) -> trt.IHostMemory | None:
    """Build one single-token BF16 decoder layer engine with in-place KV cache.

    ``_mask_shift`` is test-only for causal-mask negative controls and must remain 0 in production.
    """
    if not 1 <= max_cache_length <= config.max_position_embeddings:
        raise ValueError("GLM-4 MoE cache capacity must be within max_position_embeddings")
    builder, network, builder_config = _make_builder(verbose, quant is not None)
    net = _Network(network, quant)

    hidden = network.add_input("hidden", trt.bfloat16, (1, config.hidden_size))
    position_id = network.add_input("position_id", trt.int32, (1,))
    cache_shape = (1, config.num_key_value_heads, max_cache_length, config.head_dim)
    cache_k = network.add_input("cache_k", trt.bfloat16, cache_shape)
    cache_v = network.add_input("cache_v", trt.bfloat16, cache_shape)

    cos = net.constant(cos_bf16)
    sin = net.constant(sin_bf16)

    normed = net.rms_norm(hidden, layer_weights.input_norm, config.rms_norm_eps, axis=1)
    attn_out, present_k, present_v = _attention(
        net,
        config,
        layer_weights,
        normed,
        position_id,
        cache_k,
        cache_v,
        cos,
        sin,
        max_cache_length,
        mask_shift=_mask_shift,
        layer_idx=layer_idx,
    )
    hidden = net.add(hidden, attn_out)

    normed = net.rms_norm(hidden, layer_weights.post_attention_norm, config.rms_norm_eps, axis=1)
    if layer_weights.dense_mlp is not None:
        scales = (net.input_scale(layer_idx, "gate_up"), net.input_scale(layer_idx, "down"))
        mlp_out = _dense_mlp(net, normed, layer_weights.dense_mlp, scales)
    else:
        assert layer_weights.moe is not None
        if quant is None:
            mlp_out = _moe_mlp(net, config, normed, layer_weights.moe)
        else:
            mlp_out = _moe_mlp_fp8(net, config, normed, layer_weights.moe, layer_idx)
    hidden_out = net.add(hidden, mlp_out)

    hidden_out.name = "hidden_out"
    present_k.name = "present_k"
    present_v.name = "present_v"
    network.mark_output(hidden_out)
    network.mark_output(present_k)
    network.mark_output(present_v)

    if verbose:
        kind = "dense" if layer_weights.dense_mlp is not None else "moe"
        print(
            f"[trtmc build] glm4_moe layer {layer_idx}/{config.num_hidden_layers} ({kind}) "
            f"cache={max_cache_length}",
            file=sys.stderr,
        )
    if section is not None:
        if not builder.build_serialized_network_to_stream(
            network, builder_config, PlanWriter(section)
        ):
            raise RuntimeError(f"GLM-4 MoE layer {layer_idx} engine build failed")
        return None
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError(f"GLM-4 MoE layer {layer_idx} engine build failed")
    return plan


def build_head_engine(
    config: Glm4MoeConfig,
    final_norm: np.ndarray,
    lm_head: np.ndarray,
    *,
    verbose: bool,
    section=None,
) -> trt.IHostMemory | None:
    """Build the final RMSNorm + LM head engine producing FP32 logits."""
    builder, network, builder_config = _make_builder(verbose)
    net = _Network(network)

    hidden = network.add_input("hidden", trt.bfloat16, (1, config.hidden_size))
    normed = net.rms_norm(hidden, final_norm, config.rms_norm_eps, axis=1)
    logits = net.network.add_matrix_multiply(
        net.cast(normed, trt.float32),
        _MM.NONE,
        net.cast(net.constant(lm_head), trt.float32),
        _MM.TRANSPOSE,
    ).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)

    if verbose:
        print(
            f"[trtmc build] glm4_moe head hidden={config.hidden_size} vocab={config.vocab_size}",
            file=sys.stderr,
        )
    if section is not None:
        if not builder.build_serialized_network_to_stream(
            network, builder_config, PlanWriter(section)
        ):
            raise RuntimeError("GLM-4 MoE head engine build failed")
        return None
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("GLM-4 MoE head engine build failed")
    return plan
