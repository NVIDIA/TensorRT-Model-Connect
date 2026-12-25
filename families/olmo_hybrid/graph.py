# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Olmo Hybrid token-step graph."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16
from .config import FULL_ATTENTION, ModelConfig
from .native_kernels import add_gdn_forward


_EW = trt.ElementWiseOperation
_U = trt.UnaryOperation
_F32 = trt.float32
_BF16 = trt.bfloat16
_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE


class Graph:
    def __init__(self, network: trt.INetworkDefinition, quant=None) -> None:
        self.net = network
        self.constants: list[np.ndarray] = []
        self.quant = quant

    def const(self, values: np.ndarray, shape: tuple[int, ...] | None = None):
        array = np.ascontiguousarray(values)
        self.constants.append(array)
        if array.dtype == BF16:
            # Raw-pointer weights borrow storage until the serialized build ends.
            weights = trt.Weights(_BF16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.net.add_constant(array.shape if shape is None else shape, weights).get_output(0)

    def scalar(self, value: float, rank: int):
        return self.const(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, tensor, dtype):
        return tensor if tensor.dtype == dtype else self.net.add_cast(tensor, dtype).get_output(0)

    def ew(self, lhs, rhs, op):
        return self.net.add_elementwise(lhs, rhs, op).get_output(0)

    def unary(self, tensor, op):
        return self.net.add_unary(tensor, op).get_output(0)

    def reshape(self, tensor, shape, transpose=None):
        layer = self.net.add_shuffle(tensor)
        if transpose is not None:
            layer.first_transpose = transpose
        layer.reshape_dims = shape
        return layer.get_output(0)

    def concat(self, tensors, axis):
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def mm(self, lhs, rhs, rhs_op=_NONE):
        return self.net.add_matrix_multiply(lhs, _NONE, rhs, rhs_op).get_output(0)

    def linear(self, x, weight, name=None):
        """``x @ W.T``; FP8 when ``quant`` lists projection ``name`` (``layers.N.<stem>``)."""
        if self.quant is not None and name is not None and self.quant.quantized(name):
            return self.quant.linear(self.net, x, weight, name)
        return self.mm(x, self.const(weight), _TRANSPOSE)

    def reduce(self, x, op, axis, keep_dims=True):
        return self.net.add_reduce(x, op, 1 << axis, keep_dims).get_output(0)

    def normalize(self, x, eps, reduction):
        """Scale before squaring so finite BF16 inputs cannot overflow FP32."""
        rank = len(x.shape)
        x = self.cast(x, _F32)
        maximum = self.reduce(self.unary(x, _U.ABS), trt.ReduceOperation.MAX, rank - 1)
        scale = self.ew(maximum, self.scalar(1.0, rank), _EW.MAX)
        scaled = self.ew(x, scale, _EW.DIV)
        square = self.ew(scaled, scaled, _EW.PROD)
        statistic = self.reduce(square, reduction, rank - 1)
        root_eps = self.ew(self.scalar(math.sqrt(eps), rank), scale, _EW.DIV)
        regularized = self.ew(statistic, self.ew(root_eps, root_eps, _EW.PROD), _EW.SUM)
        return self.ew(scaled, self.unary(regularized, _U.SQRT), _EW.DIV)

    def rms_norm(self, x, gamma, eps, round_before_scale=False):
        normalized = self.normalize(x, eps, trt.ReduceOperation.AVG)
        if round_before_scale:
            normalized = self.cast(self.cast(normalized, x.dtype), _F32)
        shape = (1,) * (len(x.shape) - 1) + gamma.shape
        weight = self.cast(self.const(gamma, shape), _F32)
        return self.cast(self.ew(normalized, weight, _EW.PROD), x.dtype)

    def silu(self, x):
        x = self.cast(x, _F32)
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.ew(x, sigmoid, _EW.PROD)

    def swiglu(self, h, gate, up, down, prefix=None):
        def name(stem):
            return None if prefix is None else f"{prefix}.mlp.{stem}_proj"

        activation = self.cast(self.silu(self.linear(h, gate, name("gate"))), _BF16)
        up_out = self.linear(h, up, name("up"))
        product = self.ew(self.cast(activation, _F32), self.cast(up_out, _F32), _EW.PROD)
        return self.linear(self.cast(product, _BF16), down, name("down"))

    def output(self, name, tensor):
        tensor.name = name
        self.net.mark_output(tensor)


def _attention(g, cfg, weights, prefix, hidden, cache_k, cache_v, mask):
    def weight(name):
        return weights[f"{prefix}.{name}.weight"]

    def heads(tensor, rows):
        layer = g.net.add_shuffle(tensor)
        layer.reshape_dims = (1, rows, cfg.num_attention_heads, cfg.head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    q = g.rms_norm(g.linear(hidden, weight("q_proj")), weight("q_norm"), cfg.rms_norm_eps)
    k = g.rms_norm(g.linear(hidden, weight("k_proj")), weight("k_norm"), cfg.rms_norm_eps)
    v = g.linear(hidden, weight("v_proj"))
    keys = g.concat([cache_k, k], 0)
    values = g.concat([cache_v, v], 0)
    scale = g.scalar(1.0 / math.sqrt(cfg.head_dim), 4)
    q = g.cast(g.ew(g.cast(heads(q, 1), _F32), scale, _EW.PROD), _BF16)
    attention = g.net.add_attention(
        q, heads(keys, keys.shape[0]), heads(values, values.shape[0]), trt.AttentionNormalizationOp.SOFTMAX, False
    )
    attention.decomposable = True
    attention.mask = mask
    mixed = g.reshape(attention.get_output(0), (1, cfg.hidden_size), (0, 2, 1, 3))
    return g.linear(mixed, weight("o_proj")), k, v


def _decay(g, a, log_rate):
    """Compute exp(-exp(log_rate) * softplus(a)) without forming exp(log_rate)."""
    abs_a = g.unary(a, _U.ABS)
    log_one_plus_exp = g.unary(
        g.ew(g.scalar(1.0, 2), g.unary(g.unary(abs_a, _U.NEG), _U.EXP), _EW.SUM),
        _U.LOG,
    )
    softplus = g.ew(g.ew(a, g.scalar(0.0, 2), _EW.MAX), log_one_plus_exp, _EW.SUM)
    # For a < -8, log(softplus(a)) = a + log(1 - exp(a)/2) + O(exp(2a)).
    # This avoids losing the small increment in log(1 + exp(a)).
    tiny = g.ew(a, g.scalar(-8.0, 2), _EW.LESS)
    scaled = g.ew(g.unary(g.ew(a, g.scalar(-8.0, 2), _EW.MIN), _U.EXP), g.scalar(0.5, 2), _EW.PROD)
    correction = g.unary(g.ew(g.scalar(1.0, 2), scaled, _EW.SUB), _U.LOG)
    log_small = g.ew(a, correction, _EW.SUM)
    safe_softplus = g.ew(softplus, g.scalar(1e-8, 2), _EW.MAX)
    log_softplus = g.net.add_select(tiny, log_small, g.unary(safe_softplus, _U.LOG)).get_output(0)
    log_decay = g.ew(
        g.ew(log_softplus, log_rate, _EW.SUM),
        g.scalar(5.0, 2),
        _EW.MIN,
    )
    return g.unary(g.unary(g.unary(log_decay, _U.EXP), _U.NEG), _U.EXP)


def _delta_step(g, q, k, v, beta, decay, state, cfg):
    """One DeltaNet update in FP32 with unequal key/value dimensions."""
    shape = (cfg.linear_heads, 1, 1)
    history = g.ew(state, g.reshape(decay, shape), _EW.PROD)
    residual = g.ew(v, g.mm(k, history), _EW.SUB)
    update = g.ew(residual, g.reshape(beta, shape), _EW.PROD)
    column = g.reshape(k, (cfg.linear_heads, cfg.key_dim, 1), (0, 2, 1))
    state = g.ew(history, g.mm(column, update), _EW.SUM)
    scaled_q = g.ew(q, g.scalar(1.0 / math.sqrt(cfg.key_dim), 3), _EW.PROD)
    return g.mm(scaled_q, state), state


def _convolve(g, window, weights):
    """Keep depthwise products and their reduction FP32 until the activation boundary."""
    products = g.ew(g.cast(window, _F32), g.cast(weights, _F32), _EW.PROD)
    reduced = g.reduce(products, trt.ReduceOperation.SUM, 0)
    return g.cast(g.silu(g.cast(reduced, _BF16)), _BF16)


def _linear_attention(g, cfg, weights, prefix, hidden, conv, state):
    def weight(name):
        return weights[f"{prefix}.{name}"]

    projections = g.concat([g.linear(hidden, weight(f"{name}_proj.weight")) for name in "qkv"], 1)
    window = g.concat([conv, projections], 0)
    conv_weight = np.concatenate([weight(f"{name}_conv1d.weight") for name in "qkv"])[:, 0, :].T
    activated = _convolve(g, window, g.const(conv_weight))
    conv_out = g.net.add_slice(window, (1, 0), (cfg.kernel_size - 1, cfg.conv_width), (1, 1)).get_output(0)

    def split(start, width, dim):
        values = g.net.add_slice(activated, (0, start), (1, width), (1, 1)).get_output(0)
        return g.reshape(values, (cfg.linear_heads, 1, dim))

    q = split(0, cfg.key_width, cfg.key_dim)
    k = split(cfg.key_width, cfg.key_width, cfg.key_dim)
    v = g.cast(split(2 * cfg.key_width, cfg.value_width, cfg.value_dim), _F32)
    q = g.cast(g.cast(g.normalize(q, 1e-6, trt.ReduceOperation.SUM), _BF16), _F32)
    k = g.cast(g.cast(g.normalize(k, 1e-6, trt.ReduceOperation.SUM), _BF16), _F32)
    b = g.cast(g.linear(hidden, weight("b_proj.weight")), _F32)
    beta = g.cast(g.net.add_activation(b, trt.ActivationType.SIGMOID).get_output(0), _BF16)
    beta = g.cast(beta, _F32)
    if cfg.scale_beta:
        beta = g.ew(beta, g.scalar(2.0, 2), _EW.PROD)
    a = g.ew(
        g.cast(g.linear(hidden, weight("a_proj.weight")), _F32),
        g.cast(g.const(weight("dt_bias"), (1, cfg.linear_heads)), _F32),
        _EW.SUM,
    )
    rate = g.cast(g.const(weight("A_log"), (1, cfg.linear_heads)), _F32)
    recurrent, state_out = _delta_step(g, q, k, v, beta, _decay(g, a, rate), state, cfg)
    mixed = g.reshape(g.cast(recurrent, _BF16), (cfg.linear_heads, cfg.value_dim))
    normalized = g.rms_norm(mixed, weight("o_norm.weight"), 1e-5, round_before_scale=True)
    gate = g.reshape(g.linear(hidden, weight("g_proj.weight")), (cfg.linear_heads, cfg.value_dim))
    gated = g.ew(g.cast(normalized, _F32), g.silu(gate), _EW.PROD)
    return g.linear(g.reshape(g.cast(gated, _BF16), (1, cfg.value_width)), weight("o_proj.weight")), conv_out, state_out


def define_network(network, cfg: ModelConfig, weights: dict[str, np.ndarray], max_cache: int) -> Graph:
    g = Graph(network)
    token = network.add_input("token_id", trt.int32, (1,))
    keep = network.add_input("attention_mask", trt.float32, (1, 1, 1, max_cache + 1))
    mask = g.ew(keep, g.scalar(1.0, 4), _EW.EQUAL)
    hidden = network.add_gather(g.const(weights["model.embed_tokens.weight"]), token, 0).get_output(0)
    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{layer}"
        if kind == FULL_ATTENTION:
            shape = (max_cache, cfg.kv_width)
            k = network.add_input(f"cache_k_{layer}", _BF16, shape)
            v = network.add_input(f"cache_v_{layer}", _BF16, shape)
            mixed, k_out, v_out = _attention(g, cfg, weights, f"{prefix}.self_attn", hidden, k, v, mask)
            mixed = g.rms_norm(mixed, weights[f"{prefix}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            g.output(f"present_k_{layer}", k_out)
            g.output(f"present_v_{layer}", v_out)
        else:
            conv = network.add_input(f"cache_conv_{layer}", _BF16, (cfg.kernel_size - 1, cfg.conv_width))
            state = network.add_input(f"cache_state_{layer}", _F32, cfg.recurrent_shape)
            norm = g.rms_norm(hidden, weights[f"{prefix}.input_layernorm.weight"], cfg.rms_norm_eps)
            mixed, conv_out, state_out = _linear_attention(g, cfg, weights, f"{prefix}.linear_attn", norm, conv, state)
            g.output(f"present_conv_{layer}", conv_out)
            g.output(f"present_state_{layer}", state_out)
        hidden = g.ew(hidden, mixed, _EW.SUM)
        feed_input = hidden
        if kind != FULL_ATTENTION:
            feed_input = g.rms_norm(hidden, weights[f"{prefix}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
        feed = g.swiglu(feed_input, *(weights[f"{prefix}.mlp.{name}_proj.weight"] for name in ("gate", "up", "down")))
        if kind == FULL_ATTENTION:
            feed = g.rms_norm(feed, weights[f"{prefix}.post_feedforward_layernorm.weight"], cfg.rms_norm_eps)
        hidden = g.ew(hidden, feed, _EW.SUM)
    final = g.rms_norm(hidden, weights["model.norm.weight"], cfg.rms_norm_eps)
    g.output("logits", g.cast(g.linear(final, weights["lm_head.weight"]), _F32))
    return g


def _native_kv_attention_masks(
    g: Graph,
    token: trt.ITensor,
    cache_write_idx: trt.ITensor,
    kv_len: trt.ITensor,
    max_cache: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Build BOOL causal attention [1, 1, T, C] and active-prefix [1, 1, C, 1] masks."""
    net = g.net
    query_len = net.add_shape(token).get_output(0)
    zero_i32 = g.const(np.array(0, dtype=np.int32), ())
    one_i32 = g.const(np.array([1], dtype=np.int32), (1,))
    query_iota = net.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    query_iota.set_input(0, query_len)
    query_iota.set_input(1, zero_i32)
    query_iota.set_input(2, one_i32)
    query_positions = g.ew(query_iota.get_output(0), cache_write_idx, _EW.SUM)
    query_limits = g.ew(query_positions, one_i32, _EW.SUM)
    one_i64 = g.const(np.array([1], dtype=np.int64), (1,))
    qlim_shape = g.concat([query_len, one_i64], 0)
    qlim_2d = net.add_shuffle(query_limits)
    qlim_2d.set_input(1, qlim_shape)

    key_positions = g.const(np.arange(max_cache, dtype=np.int32).reshape(1, max_cache))
    active_len = g.reshape(kv_len, (1, 1))
    causal = g.ew(key_positions, qlim_2d.get_output(0), _EW.LESS)
    active = g.ew(key_positions, active_len, _EW.LESS)
    valid = g.ew(causal, active, _EW.AND)

    valid_shape = net.add_shape(valid).get_output(0)
    leading_ones = g.const(np.array([1, 1], dtype=np.int64), (2,))
    mask_shape = g.concat([leading_ones, valid_shape], 0)
    attn_mask = net.add_shuffle(valid)
    attn_mask.set_input(1, mask_shape)
    active_prefix = g.reshape(active, (1, 1, max_cache, 1))
    return attn_mask.get_output(0), active_prefix


def _quant_name(prefix: str, stem: str) -> str:
    """Quantization key ``layers.N.<module>.<stem>`` of a ``model.layers.N.<module>`` projection."""
    return f"{prefix.removeprefix('model.')}.{stem}"


def _attention_dynamic(g, cfg, weights, prefix, hidden, cache_k, cache_v, cache_write_idx, attn_mask, active_prefix):
    def weight(name):
        return weights[f"{prefix}.{name}.weight"]

    def linear(x, stem):
        return g.linear(x, weight(stem), _quant_name(prefix, stem))

    def heads_4d(tensor):
        layer = g.net.add_shuffle(tensor)
        layer.reshape_dims = (1, -1, cfg.num_attention_heads, cfg.head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    q = g.rms_norm(linear(hidden, "q_proj"), weight("q_norm"), cfg.rms_norm_eps)
    k = g.rms_norm(linear(hidden, "k_proj"), weight("k_norm"), cfg.rms_norm_eps)
    v = linear(hidden, "v_proj")
    q_4d = heads_4d(q)
    k_4d = heads_4d(k)
    v_4d = heads_4d(v)

    update_k = g.net.add_kv_cache_update(cache_k, k_4d, cache_write_idx, trt.KVCacheMode.LINEAR)
    update_v = g.net.add_kv_cache_update(cache_v, v_4d, cache_write_idx, trt.KVCacheMode.LINEAR)
    if update_k is None or update_v is None:
        raise RuntimeError("Olmo Hybrid: TensorRT failed to create KV cache update layers")
    cache_k_out = update_k.get_output(0)
    cache_v_out = update_v.get_output(0)
    zero_bf16 = g.cast(g.scalar(0.0, 4), _BF16)
    safe_k = g.net.add_select(active_prefix, cache_k_out, zero_bf16).get_output(0)
    safe_v = g.net.add_select(active_prefix, cache_v_out, zero_bf16).get_output(0)

    scale = g.scalar(1.0 / math.sqrt(cfg.head_dim), 4)
    q_scaled = g.cast(g.ew(g.cast(q_4d, _F32), scale, _EW.PROD), _BF16)
    scores = g.mm(q_scaled, safe_k, _TRANSPOSE)
    blocked = g.cast(g.scalar(-1.0e30, 4), _BF16)
    masked_scores = g.net.add_select(attn_mask, scores, blocked).get_output(0)
    softmax = g.net.add_softmax(masked_scores)
    if softmax is None:
        raise RuntimeError("Olmo Hybrid: TensorRT rejected native KV attention softmax layer")
    softmax.axes = 1 << 3
    context = g.mm(softmax.get_output(0), safe_v)
    mixed = g.reshape(context, (-1, cfg.hidden_size), (0, 2, 1, 3))
    return linear(mixed, "o_proj"), cache_k_out, cache_v_out


def _linear_attention_dynamic(g, cfg, weights, prefix, hidden, conv, state, max_chunk: int):
    def weight(name):
        return weights[f"{prefix}.{name}"]

    def linear(x, stem):
        return g.linear(x, weight(f"{stem}.weight"), _quant_name(prefix, stem))

    qkv = g.concat([linear(hidden, f"{name}_proj") for name in "qkv"], 1)
    gate = linear(hidden, "g_proj")
    a_raw = g.linear(hidden, weight("a_proj.weight"))
    b_raw = g.linear(hidden, weight("b_proj.weight"))
    conv_weight = np.concatenate([weight(f"{name}_conv1d.weight") for name in "qkv"])[:, 0, :].T
    conv_w = g.const(np.ascontiguousarray(conv_weight))
    a_log = g.const(np.ascontiguousarray(weight("A_log").astype(np.float32)))
    dt_bias = g.const(np.ascontiguousarray(weight("dt_bias").astype(np.float32)))
    norm_w = g.const(np.ascontiguousarray(weight("o_norm.weight").astype(np.float32)))

    gated, conv_out, state_out = add_gdn_forward(
        g.net,
        qkv=qkv,
        gate=gate,
        a_raw=a_raw,
        b_raw=b_raw,
        conv_state_in=conv,
        conv_w=conv_w,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_w=norm_w,
        state_in=state,
        num_heads=cfg.linear_heads,
        key_dim=cfg.key_dim,
        value_dim=cfg.value_dim,
        kernel_size=cfg.kernel_size,
        scale_beta=cfg.scale_beta,
        max_tokens=max_chunk,
        norm_eps=1e-5,
    )
    return linear(gated, "o_proj"), conv_out, state_out


def define_dynamic_network(
    network,
    cfg: ModelConfig,
    weights: dict[str, np.ndarray],
    max_cache: int,
    max_chunk: int,
    quant=None,
) -> Graph:
    """``quant`` (a ``quantization.QuantContext``) makes the projections it lists FP8."""
    g = Graph(network, quant)
    token = network.add_input("token_id", trt.int32, (-1,))
    cache_write_idx = network.add_input("cache_write_idx", trt.int32, (1,))
    kv_len = network.add_input("kv_len", trt.int32, (1,))
    hidden = network.add_gather(g.const(weights["model.embed_tokens.weight"]), token, 0).get_output(0)
    kv_shape = (1, cfg.num_attention_heads, max_cache, cfg.head_dim)
    attn_mask, active_prefix = _native_kv_attention_masks(g, token, cache_write_idx, kv_len, max_cache)
    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{layer}"
        if kind == FULL_ATTENTION:
            k = network.add_input(f"cache_k_{layer}", _BF16, kv_shape)
            v = network.add_input(f"cache_v_{layer}", _BF16, kv_shape)
            mixed, k_out, v_out = _attention_dynamic(
                g, cfg, weights, f"{prefix}.self_attn", hidden, k, v, cache_write_idx, attn_mask, active_prefix
            )
            mixed = g.rms_norm(mixed, weights[f"{prefix}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            g.output(f"cache_k_out_{layer}", k_out)
            g.output(f"cache_v_out_{layer}", v_out)
        else:
            conv = network.add_input(f"cache_conv_{layer}", _BF16, (cfg.kernel_size - 1, cfg.conv_width))
            state = network.add_input(f"cache_state_{layer}", _F32, cfg.recurrent_shape)
            norm = g.rms_norm(hidden, weights[f"{prefix}.input_layernorm.weight"], cfg.rms_norm_eps)
            mixed, conv_out, state_out = _linear_attention_dynamic(
                g, cfg, weights, f"{prefix}.linear_attn", norm, conv, state, max_chunk
            )
            g.output(f"present_conv_{layer}", conv_out)
            g.output(f"present_state_{layer}", state_out)
        hidden = g.ew(hidden, mixed, _EW.SUM)
        feed_input = hidden
        if kind != FULL_ATTENTION:
            feed_input = g.rms_norm(hidden, weights[f"{prefix}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
        feed = g.swiglu(
            feed_input,
            *(weights[f"{prefix}.mlp.{name}_proj.weight"] for name in ("gate", "up", "down")),
            prefix=prefix.removeprefix("model."),
        )
        if kind == FULL_ATTENTION:
            feed = g.rms_norm(feed, weights[f"{prefix}.post_feedforward_layernorm.weight"], cfg.rms_norm_eps)
        hidden = g.ew(hidden, feed, _EW.SUM)
    final = g.rms_norm(hidden, weights["model.norm.weight"], cfg.rms_norm_eps)
    seq_len = g.cast(network.add_shape(token).get_output(0), trt.int32)
    last_idx = g.ew(seq_len, g.const(np.array([1], dtype=np.int32)), _EW.SUB)
    last_hidden = network.add_gather(final, last_idx, 0).get_output(0)
    g.output("logits", g.cast(g.linear(last_hidden, weights["lm_head.weight"]), _F32))
    return g
