# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed BF16 AFMoE decoder with separate prefill and decode profiles."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

import ml_dtypes

from .config import SLIDING_ATTENTION, AfmoeConfig


# Prefill chunk bounds of the multi-row profile.
PREFILL_OPT_ROWS = 16
PREFILL_MAX_ROWS = 32

_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE
_EW = trt.ElementWiseOperation


def layer_tensor_name(stem: str, layer: int) -> str:
    return f"{stem}_{layer}"


class _Graph:
    """Network plus the host arrays its raw-pointer constants reference."""

    def __init__(self, network: trt.INetworkDefinition, work: trt.DataType, quant=None) -> None:
        self.net = network
        self.work = work
        self.quant = quant
        self._keep: list[np.ndarray] = []

    def const(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.ascontiguousarray(array)
        shape = tuple(array.shape) if shape is None else shape
        # TensorRT keeps only a pointer to the host data; every array must outlive the build.
        self._keep.append(array)
        if array.dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.net.add_constant(shape, weights).get_output(0)

    def scalar(self, value: float, rank: int, dtype: trt.DataType) -> trt.ITensor:
        tensor = self.const(np.full((1,) * rank, value, dtype=np.float32))
        return self.cast(tensor, dtype)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def ew(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(a, b, op).get_output(0)

    def unary(self, a: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(a, op).get_output(0)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(
        self, x: trt.ITensor, weight: np.ndarray, dtype: trt.DataType = trt.bfloat16
    ) -> trt.ITensor:
        """Keep weights packed and request FP32 accumulation in the graph."""
        rank = len(x.shape)
        w = self.const(weight, (1,) * (rank - weight.ndim) + tuple(weight.shape))
        gemm = self.net.add_matrix_multiply(
            self.cast(x, trt.float32), _NONE, self.cast(w, trt.float32), _TRANSPOSE
        )
        return self.cast(gemm.get_output(0), dtype)

    def product(self, x: trt.ITensor, w: dict, key: str) -> trt.ITensor:
        """``x @ w[key].T``; quantized when the build has a quantization context."""
        if self.quant is not None:
            return self.quant.matmul(self, x, w[key], key)
        return self.linear(x, w[key])

    def rms_norm(self, x: trt.ITensor, gamma: np.ndarray, eps: float, axis: int) -> trt.ITensor:
        """``(gamma * x / sqrt(mean(x^2) + eps)).to(dtype)`` with FP32 statistics."""
        rank = len(x.shape)
        xf = self.cast(x, trt.float32)
        magnitude = self.unary(xf, trt.UnaryOperation.ABS)
        maximum = self.net.add_reduce(
            magnitude, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
        ).get_output(0)
        eps_root = self.scalar(math.sqrt(eps), rank, trt.float32)
        scale = self.ew(maximum, eps_root, _EW.MAX)
        scaled = self.ew(xf, scale, _EW.DIV)
        scaled_eps = self.ew(eps_root, scale, _EW.DIV)
        mean = self.net.add_reduce(
            self.ew(scaled, scaled, _EW.PROD), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        variance = self.ew(mean, self.ew(scaled_eps, scaled_eps, _EW.PROD), _EW.SUM)
        denom = self.unary(variance, trt.UnaryOperation.SQRT)
        normalized = self.ew(scaled, denom, _EW.DIV)
        shape = [1] * rank
        shape[axis] = gamma.shape[0]
        weight = self.cast(self.const(gamma, tuple(shape)), trt.float32)
        return self.cast(self.ew(normalized, weight, _EW.PROD), x.dtype)


def _rows_to_heads(g: _Graph, x: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """``[rows, heads * head_dim]`` -> ``[1, heads, rows, head_dim]``."""
    split = g.net.add_shuffle(x)
    split.reshape_dims = (-1, heads, head_dim)
    split.second_transpose = trt.Permutation([1, 0, 2])
    return g.reshape(split.get_output(0), (1, heads, -1, head_dim))


def _heads_to_rows(g: _Graph, x: trt.ITensor, width: int) -> trt.ITensor:
    """``[1, heads, rows, head_dim]`` -> ``[rows, heads * head_dim]``."""
    merge = g.net.add_shuffle(x)
    merge.first_transpose = trt.Permutation([0, 2, 1, 3])
    merge.reshape_dims = (-1, width)
    return merge.get_output(0)


def _rope(
    g: _Graph,
    x: trt.ITensor,
    heads: int,
    head_dim: int,
    tables: tuple[trt.ITensor, trt.ITensor],
    position_rows: trt.ITensor,
    rotary_dim: int,
) -> trt.ITensor:
    """Rotate-half RoPE on the first ``rotary_dim`` channels of every head."""
    layer = g.net.add_rotary_embedding(
        _rows_to_heads(g, x, heads, head_dim), tables[0], tables[1], False, rotary_dim
    )
    layer.set_input(3, position_rows)
    return _heads_to_rows(g, layer.get_output(0), heads * head_dim)


def _mask_4d(g: _Graph, mask: trt.ITensor) -> trt.ITensor:
    """``[rows, keys]`` -> ``[1, 1, rows, keys]``."""
    shape = g.net.add_shape(mask).get_output(0)
    ones = g.const(np.array([1, 1], dtype=np.int64))
    target = g.net.add_concatenation([ones, shape])
    target.axis = 0
    layer = g.net.add_shuffle(mask)
    layer.set_input(1, target.get_output(0))
    return layer.get_output(0)


def _sliding_window_mask(
    g: _Graph,
    mask: trt.ITensor,
    position_id: trt.ITensor,
    max_cache: int,
    window: int,
) -> trt.ITensor:
    """Hide keys more than ``window - 1`` positions behind each query row.

    Key column ``c < max_cache`` is cache row ``c`` (position ``c``); key column
    ``max_cache + j`` is new row ``j`` at ``position_id[j]``. Query row ``i``
    keeps keys at positions ``>= position_id[i] - (window - 1)``.
    """
    positions = position_id
    cache_positions = g.const(np.arange(max_cache, dtype=np.int32))
    keys = g.net.add_concatenation([cache_positions, positions])
    keys.axis = 0
    key_row = g.reshape(keys.get_output(0), (1, -1))
    query_column = g.reshape(positions, (-1, 1))
    oldest = g.ew(query_column, g.scalar(window - 1, 2, trt.int32), _EW.SUB)
    outside = g.ew(key_row, oldest, _EW.LESS)
    penalty = g.net.add_select(
        outside, g.scalar(-math.inf, 2, trt.float32), g.scalar(0, 2, trt.float32)
    ).get_output(0)
    return g.ew(mask, g.cast(penalty, mask.dtype), _EW.SUM)


def _hard_mask(g: _Graph, mask: trt.ITensor) -> trt.ITensor:
    allowed = g.ew(mask, g.scalar(0, 2, trt.float32), _EW.EQUAL)
    additive = g.net.add_select(
        allowed, g.scalar(0, 2, trt.float32), g.scalar(-math.inf, 2, trt.float32)
    ).get_output(0)
    return g.cast(additive, g.work)


def _attention_context(g: _Graph, q, k, v, mask, heads, kv_heads, head_dim):
    attention = g.net.add_attention(
        q,
        _rows_to_heads(g, k, kv_heads, head_dim),
        _rows_to_heads(g, v, kv_heads, head_dim),
        trt.AttentionNormalizationOp.SOFTMAX,
        False,
    )
    attention.decomposable = True
    attention.mask = _mask_4d(g, mask)
    return _heads_to_rows(g, attention.get_output(0), heads * head_dim)


def _attention(
    g: _Graph,
    cfg: AfmoeConfig,
    w: dict[str, np.ndarray],
    p: str,
    layer: int,
    normed: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    mask: trt.ITensor,
    position_rows: trt.ITensor,
    tables: tuple[trt.ITensor, trt.ITensor],
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    heads = cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    width = heads * head_dim
    kind = cfg.layer_types[layer]

    q = g.linear(normed, w[f"{p}.q_proj.weight"])
    k = g.linear(normed, w[f"{p}.k_proj.weight"])
    v = g.linear(normed, w[f"{p}.v_proj.weight"])
    q = g.reshape(
        g.rms_norm(
            g.reshape(q, (-1, heads, head_dim)), w[f"{p}.q_norm.weight"], cfg.rms_norm_eps, 2
        ),
        (-1, width),
    )
    k = g.reshape(
        g.rms_norm(
            g.reshape(k, (-1, kv_heads, head_dim)), w[f"{p}.k_norm.weight"], cfg.rms_norm_eps, 2
        ),
        (-1, cfg.kv_width),
    )
    if kind == SLIDING_ATTENTION:
        q = _rope(g, q, heads, head_dim, tables, position_rows, head_dim)
        k = _rope(g, k, kv_heads, head_dim, tables, position_rows, head_dim)

    keys = g.net.add_concatenation([cache_k, k])
    keys.axis = 0
    values = g.net.add_concatenation([cache_v, v])
    values.axis = 0
    # IAttention does not scale scores; scale Q in FP32 and round once.
    q_scaled = g.cast(
        g.ew(
            g.cast(_rows_to_heads(g, q, heads, head_dim), trt.float32),
            g.scalar(1.0 / math.sqrt(head_dim), 4, trt.float32),
            _EW.PROD,
        ),
        g.work,
    )
    context = _attention_context(
        g, q_scaled, keys.get_output(0), values.get_output(0), mask, heads, kv_heads, head_dim
    )
    gate = g.linear(normed, w[f"{p}.gate_proj.weight"])
    return g.linear(_attention_gate(g, context, gate), w[f"{p}.o_proj.weight"]), k, v


def _sigmoid_f32(g: _Graph, value: trt.ITensor) -> trt.ITensor:
    return g.net.add_activation(g.cast(value, trt.float32), trt.ActivationType.SIGMOID).get_output(
        0
    )


def _attention_gate(g: _Graph, context: trt.ITensor, gate: trt.ITensor) -> trt.ITensor:
    return g.ew(context, g.cast(_sigmoid_f32(g, gate), context.dtype), _EW.PROD)


def _swiglu(g: _Graph, x: trt.ITensor, w: dict, prefix: str) -> trt.ITensor:
    """SwiGLU feed-forward; every feed-forward product follows the quantization recipe."""
    gate = g.cast(g.product(x, w, f"{prefix}.gate_proj.weight"), trt.float32)
    up = g.product(x, w, f"{prefix}.up_proj.weight")
    activated = g.cast(g.ew(gate, _sigmoid_f32(g, gate), _EW.PROD), g.work)
    return g.product(g.ew(activated, up, _EW.PROD), w, f"{prefix}.down_proj.weight")


def _routing_weights(
    g: _Graph, logits: trt.ITensor, bias: np.ndarray, count: int, scale: float
) -> trt.ITensor:
    experts = bias.shape[0]
    scores = _sigmoid_f32(g, logits)
    selection = g.ew(scores, g.const(bias, (1, experts)), _EW.SUM)
    chosen = g.net.add_topk(selection, trt.TopKOperation.MAX, count, 1 << 1).get_output(1)
    gather = g.net.add_gather_v2(scores, chosen, trt.GatherMode.ELEMENT)
    gather.axis = 1
    picked = gather.get_output(0)
    total = g.net.add_reduce(picked, trt.ReduceOperation.SUM, 1 << 1, keep_dims=True).get_output(0)
    denominator = g.ew(total, g.scalar(1e-20, 2, trt.float32), _EW.SUM)
    weights = g.ew(g.ew(picked, denominator, _EW.DIV), g.scalar(scale, 2, trt.float32), _EW.PROD)

    # Convert the compact selection to [experts, rows, 1] for batched expert matmuls.
    expert_ids = g.const(np.arange(experts, dtype=np.int32).reshape(1, 1, experts))
    selected = g.ew(g.reshape(chosen, (0, 0, 1)), expert_ids, _EW.EQUAL)
    selected_weights = g.net.add_select(
        selected, g.reshape(weights, (0, 0, 1)), g.scalar(0, 3, trt.float32)
    ).get_output(0)
    dense = g.net.add_reduce(
        selected_weights, trt.ReduceOperation.SUM, 1 << 1, keep_dims=False
    ).get_output(0)
    transposed = g.net.add_shuffle(dense)
    transposed.first_transpose = trt.Permutation([1, 0])
    transposed.reshape_dims = (0, 0, 1)
    return transposed.get_output(0)


def _weighted_expert_sum(g: _Graph, outputs: trt.ITensor, weights: trt.ITensor) -> trt.ITensor:
    expert_out = g.cast(outputs, trt.float32)
    # Select zero before multiplying, so a nonfinite unselected expert cannot poison the sum.
    zero = g.scalar(0, 3, trt.float32)
    active = g.ew(weights, zero, _EW.GREATER)
    selected = g.net.add_select(active, expert_out, zero).get_output(0)
    # Match the reference's storage boundary without narrowing the reduction.
    products = g.cast(g.ew(selected, weights, _EW.PROD), outputs.dtype)
    return g.net.add_reduce(
        g.cast(products, trt.float32), trt.ReduceOperation.SUM, 1, keep_dims=False
    ).get_output(0)


def _moe(
    g: _Graph, cfg: AfmoeConfig, w: dict[str, np.ndarray], p: str, x: trt.ITensor
) -> trt.ITensor:
    weights = _routing_weights(
        g,
        g.linear(x, w[f"{p}.router.gate.weight"]),
        w[f"{p}.expert_bias"],
        cfg.num_experts_per_tok,
        cfg.route_scale,
    )
    outputs = _swiglu(g, g.reshape(x, (1, -1, cfg.hidden_size)), w, f"{p}.experts")
    routed = _weighted_expert_sum(g, outputs, weights)
    shared = _swiglu(g, x, w, f"{p}.shared_experts")
    return _combine_experts(g, routed, shared)


def _combine_experts(g: _Graph, routed: trt.ITensor, shared: trt.ITensor) -> trt.ITensor:
    return g.ew(g.cast(routed, shared.dtype), shared, _EW.SUM)


def _last_row(g: _Graph, rows: trt.ITensor, width: int) -> trt.ITensor:
    shape = g.net.add_shape(rows).get_output(0)
    one_row = g.const(np.array([1, width], dtype=np.int64))
    start = g.ew(shape, one_row, _EW.SUB)
    layer = g.net.add_slice(rows, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rotary_tables(theta: float, head_dim: int, max_cache: int) -> tuple[np.ndarray, np.ndarray]:
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    inverse = np.float32(1) / np.power(np.float32(theta), exponents)
    phase = np.arange(max_cache, dtype=np.float32)[:, None] * inverse
    return np.cos(phase).astype(ml_dtypes.bfloat16), np.sin(phase).astype(ml_dtypes.bfloat16)


def define_network(
    network: trt.INetworkDefinition,
    cfg: AfmoeConfig,
    w: dict[str, np.ndarray],
    max_cache: int,
    quant=None,
) -> _Graph:
    """Populate ``network``; the returned graph must live until the engine is built.

    ``quant`` (a ``quantization.QuantContext``) quantizes the feed-forward products.
    """
    work = trt.bfloat16
    g = _Graph(network, work, quant)
    kv_width = cfg.kv_width

    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    mask = _hard_mask(g, network.add_input("attention_mask", trt.float32, (-1, -1)))
    position_rows = g.reshape(position_id, (1, -1))
    caches = [
        (
            network.add_input(layer_tensor_name("cache_k", i), work, (max_cache, kv_width)),
            network.add_input(layer_tensor_name("cache_v", i), work, (max_cache, kv_width)),
        )
        for i in range(cfg.num_hidden_layers)
    ]

    cos, sin = _rotary_tables(cfg.rope_theta, cfg.head_dim, max_cache)
    tables = (g.const(cos), g.const(sin))
    window_mask = _sliding_window_mask(g, mask, position_id, max_cache, cfg.sliding_window)
    hidden = network.add_gather(g.const(w["model.embed_tokens.weight"]), token_id, 0).get_output(0)
    if cfg.mup_enabled:
        hidden = g.cast(
            g.ew(
                g.cast(hidden, trt.float32), g.scalar(cfg.embedding_scale, 2, trt.float32), _EW.PROD
            ),
            work,
        )
    for layer in range(cfg.num_hidden_layers):
        p = f"model.layers.{layer}"
        layer_mask = window_mask if cfg.layer_types[layer] == SLIDING_ATTENTION else mask
        normed = g.rms_norm(hidden, w[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps, 1)
        attn, present_k, present_v = _attention(
            g,
            cfg,
            w,
            f"{p}.self_attn",
            layer,
            normed,
            *caches[layer],
            layer_mask,
            position_rows,
            tables,
        )
        attn = g.rms_norm(attn, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps, 1)
        hidden = g.ew(hidden, attn, _EW.SUM)
        normed = g.rms_norm(hidden, w[f"{p}.pre_mlp_layernorm.weight"], cfg.rms_norm_eps, 1)
        mlp = (
            _swiglu(g, normed, w, f"{p}.mlp")
            if layer < cfg.num_dense_layers
            else _moe(g, cfg, w, f"{p}.mlp", normed)
        )
        mlp = g.rms_norm(mlp, w[f"{p}.post_mlp_layernorm.weight"], cfg.rms_norm_eps, 1)
        hidden = g.ew(hidden, mlp, _EW.SUM)
        present_k.name = layer_tensor_name("present_k", layer)
        present_v.name = layer_tensor_name("present_v", layer)
        network.mark_output(present_k)
        network.mark_output(present_v)

    hidden = g.rms_norm(
        _last_row(g, hidden, cfg.hidden_size), w["model.norm.weight"], cfg.rms_norm_eps, 1
    )
    logits = g.linear(hidden, w["lm_head.weight"], trt.float32)
    logits.name = "logits"
    network.mark_output(logits)
    return g


def add_profiles(builder: trt.Builder, config: trt.IBuilderConfig, max_cache: int) -> int:
    """Profile 0 prefills ``1..chunk`` rows; profile 1 decodes one row."""
    chunk = min(PREFILL_MAX_ROWS, max_cache)
    optimum = min(PREFILL_OPT_ROWS, chunk)
    for opt_rows, max_rows in ((optimum, chunk), (1, 1)):
        profile = builder.create_optimization_profile()
        for name in ("token_id", "position_id"):
            profile.set_shape(name, (1,), (opt_rows,), (max_rows,))
        profile.set_shape(
            "attention_mask",
            (1, max_cache + 1),
            (opt_rows, max_cache + opt_rows),
            (max_rows, max_cache + max_rows),
        )
        config.add_optimization_profile(profile)
    return chunk
