# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Olmo 3 post-norm decoder with dual-profile prefill and decode."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16
from .config import SLIDING_ATTENTION, ModelConfig
from .rope import rope_tables


# Prefill chunk bounds of the multi-row profile.
PREFILL_OPT_ROWS = 64
PREFILL_MAX_ROWS = 128
_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE
_EW = trt.ElementWiseOperation


def layer_tensor_name(stem: str, layer: int) -> str:
    return f"{stem}_{layer}"


def quantized_name(key: str) -> str:
    """``model.layers.N.mlp.up_proj`` -> ``layer.N.w_up`` (the scale-file name)."""
    from .quantization import STEMS

    _, _, layer, stem = key.split(".", 3)
    return f"layer.{layer}.{STEMS.get(stem, stem)}"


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
        if array.dtype == BF16:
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

    def linear(self, x: trt.ITensor, weight: np.ndarray) -> trt.ITensor:
        """``x @ weight.T`` for a ``[out, in]`` checkpoint weight."""
        rank = len(x.shape)
        w = self.const(weight, (1,) * (rank - 2) + tuple(weight.shape))
        return self.net.add_matrix_multiply(x, _NONE, w, _TRANSPOSE).get_output(0)

    def projection(self, x: trt.ITensor, weights: dict[str, np.ndarray], key: str) -> trt.ITensor:
        """``x @ W.T`` for checkpoint projection ``key``, FP8 when the quantization lists it."""
        weight = weights[f"{key}.weight"]
        if self.quant is not None:
            name = quantized_name(key)
            if self.quant.quantized(name):
                return self.quant.linear(self.net, x, weight, name)
        return self.linear(x, weight)

    def rms_norm(self, x: trt.ITensor, gamma: np.ndarray, eps: float, axis: int) -> trt.ITensor:
        """``(gamma * x / sqrt(mean(x^2) + eps)).to(dtype)`` with FP32 statistics."""
        rank = len(x.shape)
        xf = self.cast(x, trt.float32)
        maximum = self.net.add_reduce(
            self.unary(xf, trt.UnaryOperation.ABS), trt.ReduceOperation.MAX,
            1 << axis, keep_dims=True,
        ).get_output(0)
        # BF16 can contain values whose square overflows even in FP32.
        scale = self.ew(maximum, self.scalar(1.0, rank, trt.float32), _EW.MAX)
        scaled = self.ew(xf, scale, _EW.DIV)
        mean = self.net.add_reduce(
            self.ew(scaled, scaled, _EW.PROD), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        root_eps = self.ew(self.scalar(math.sqrt(eps), rank, trt.float32), scale, _EW.DIV)
        denom = self.unary(
            self.ew(mean, self.ew(root_eps, root_eps, _EW.PROD), _EW.SUM),
            trt.UnaryOperation.SQRT,
        )
        normalized = self.ew(scaled, denom, _EW.DIV)
        shape = [1] * rank
        shape[axis] = gamma.shape[0]
        scale = self.cast(self.const(gamma, tuple(shape)), trt.float32)
        return self.cast(self.ew(normalized, scale, _EW.PROD), x.dtype)

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.ew(x, sigmoid, _EW.PROD)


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
    positions = g.cast(position_id, trt.float32)
    cache_positions = g.const(np.arange(max_cache, dtype=np.float32))
    keys = g.net.add_concatenation([cache_positions, positions])
    keys.axis = 0
    key_row = g.reshape(keys.get_output(0), (1, -1))
    query_column = g.reshape(positions, (-1, 1))
    oldest = g.ew(query_column, g.scalar(float(window - 1), 2, trt.float32), _EW.SUB)
    outside = g.ew(key_row, oldest, _EW.LESS)
    within = g.unary(outside, trt.UnaryOperation.NOT)
    return g.ew(mask, within, _EW.AND)


def _attention(
    g: _Graph,
    cfg: ModelConfig,
    w: dict[str, np.ndarray],
    p: str,
    hidden: trt.ITensor,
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

    q = g.rms_norm(g.projection(hidden, w, f"{p}.q_proj"), w[f"{p}.q_norm.weight"], cfg.rms_norm_eps, 1)
    k = g.rms_norm(g.projection(hidden, w, f"{p}.k_proj"), w[f"{p}.k_norm.weight"], cfg.rms_norm_eps, 1)
    v = g.projection(hidden, w, f"{p}.v_proj")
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
    attention = g.net.add_attention(
        q_scaled,
        _rows_to_heads(g, keys.get_output(0), kv_heads, head_dim),
        _rows_to_heads(g, values.get_output(0), kv_heads, head_dim),
        trt.AttentionNormalizationOp.SOFTMAX,
        False,
    )
    attention.decomposable = True
    attention.mask = _mask_4d(g, mask)
    context = _heads_to_rows(g, attention.get_output(0), width)

    return g.projection(context, w, f"{p}.o_proj"), k, v


def _swiglu(g: _Graph, x: trt.ITensor, w: dict[str, np.ndarray], p: str) -> trt.ITensor:
    gate_values = g.cast(g.projection(x, w, f"{p}.gate_proj"), trt.float32)
    up_values = g.cast(g.projection(x, w, f"{p}.up_proj"), trt.float32)
    activated = g.cast(g.silu(gate_values), g.work)
    product = g.ew(g.cast(activated, trt.float32), up_values, _EW.PROD)
    return g.projection(g.cast(product, g.work), w, f"{p}.down_proj")


def _last_row(g: _Graph, rows: trt.ITensor, width: int) -> trt.ITensor:
    shape = g.net.add_shape(rows).get_output(0)
    one_row = g.const(np.array([1, width], dtype=np.int64))
    start = g.ew(shape, one_row, _EW.SUB)
    layer = g.net.add_slice(rows, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def define_network(
    network: trt.INetworkDefinition,
    cfg: ModelConfig,
    weights: dict[str, np.ndarray],
    max_cache: int,
    quant=None,
) -> _Graph:
    """Populate the network. The returned graph owns build-time constant arrays.

    ``quant`` (a ``quantization.QuantContext``) makes the listed projections FP8.
    """
    work = trt.bfloat16 if weights["model.embed_tokens.weight"].dtype == BF16 else trt.float32
    g = _Graph(network, work, quant)
    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    additive_mask = network.add_input("attention_mask", trt.float32, (-1, -1))
    mask = g.ew(additive_mask, g.scalar(0.0, 2, trt.float32), _EW.EQUAL)
    position_rows = g.reshape(position_id, (1, -1))
    caches = [
        (
            network.add_input(layer_tensor_name("cache_k", i), work, (max_cache, cfg.kv_width)),
            network.add_input(layer_tensor_name("cache_v", i), work, (max_cache, cfg.kv_width)),
        )
        for i in range(cfg.num_hidden_layers)
    ]
    cos, sin = rope_tables(cfg, max_cache)
    tables = g.cast(g.const(cos), work), g.cast(g.const(sin), work)
    window_mask = _sliding_window_mask(g, mask, position_id, max_cache, cfg.sliding_window)

    hidden = network.add_gather(g.const(weights["model.embed_tokens.weight"]), token_id, 0).get_output(0)
    for layer, kind in enumerate(cfg.layer_types):
        p = f"model.layers.{layer}"
        layer_mask = window_mask if kind == SLIDING_ATTENTION else mask
        attention, present_k, present_v = _attention(
            g, cfg, weights, f"{p}.self_attn", hidden, *caches[layer], layer_mask, position_rows, tables
        )
        hidden = g.ew(
            hidden,
            g.rms_norm(attention, weights[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps, 1),
            _EW.SUM,
        )
        ff = _swiglu(g, hidden, weights, f"{p}.mlp")
        hidden = g.ew(
            hidden,
            g.rms_norm(ff, weights[f"{p}.post_feedforward_layernorm.weight"], cfg.rms_norm_eps, 1),
            _EW.SUM,
        )
        present_k.name = layer_tensor_name("present_k", layer)
        present_v.name = layer_tensor_name("present_v", layer)
        network.mark_output(present_k)
        network.mark_output(present_v)


    hidden = g.rms_norm(_last_row(g, hidden, cfg.hidden_size), weights["model.norm.weight"], cfg.rms_norm_eps, 1)
    logits = g.cast(g.linear(hidden, weights["lm_head.weight"]), trt.float32)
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
