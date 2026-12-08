# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed GraniteMoE prefill and decode network."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16, GraniteMoeWeights
from .config import GraniteMoeConfig


# Prefill chunk bounds of the multi-row profile.
PREFILL_OPT_ROWS = 64
PREFILL_MAX_ROWS = 128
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

    def linear(self, x: trt.ITensor, weight: np.ndarray, *, fp32: bool = False) -> trt.ITensor:
        """``x @ weight.T`` for a ``[out, in]`` checkpoint weight."""
        rank = len(x.shape)
        w = self.const(weight, (1,) * (rank - 2) + tuple(weight.shape))
        return self.matmul(x, w, _TRANSPOSE, fp32=fp32)

    def project(self, x: trt.ITensor, weight: np.ndarray) -> trt.ITensor:
        """``x @ weight.T`` for a ``[out, in]`` checkpoint weight, as a weight GEMM."""
        rank = len(x.shape)
        w = self.const(weight, (1,) * (rank - 2) + tuple(weight.shape))
        return self.weight_matmul(x, w, _TRANSPOSE)

    def weight_product(self, x: trt.ITensor, weights, key: str) -> trt.ITensor:
        """``x @ weights[key].T`` over the last two axes; FP8 when the recipe quantizes ``key``."""
        from .quantization import quantized_name

        name = quantized_name(key)
        if self.quant is not None and self.quant.quantized(name):
            return self.quant.matmul(self, x, weights[key], name)
        if weights[key].ndim == 2:
            return self.project(x, weights[key])
        return self.weight_matmul(x, self.const(weights[key]), _TRANSPOSE)

    def weight_matmul(self, x, weight, operation) -> trt.ITensor:
        """``x`` times a checkpoint weight constant, with a float32 result.

        A BF16 build rounds ``x`` to BF16 and multiplies in BF16 (FP32
        accumulation), as Transformers BF16 does; an FP32 build multiplies in FP32.
        """
        if self.work != trt.bfloat16:
            return self.matmul(x, weight, operation, fp32=True)
        x = self.cast(x, trt.bfloat16)
        product = self.net.add_matrix_multiply(x, _NONE, weight, operation).get_output(0)
        return self.cast(product, trt.float32)

    def matmul(self, x, weight, operation, *, fp32):
        if fp32:
            x = self.cast(x, trt.float32)
            weight = self.cast(weight, trt.float32)
        return self.net.add_matrix_multiply(x, _NONE, weight, operation).get_output(0)

    def rms_norm(self, x: trt.ITensor, gamma: np.ndarray, eps: float, axis: int) -> trt.ITensor:
        """``gamma * (x / sqrt(mean(x^2) + eps)).to(dtype)`` with FP32 statistics."""
        rank = len(x.shape)
        xf = self.cast(x, trt.float32)
        magnitude = self.unary(xf, trt.UnaryOperation.ABS)
        peak = self.net.add_reduce(
            magnitude, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
        ).get_output(0)
        # Scale before squaring, including when finite BF16 inputs exceed sqrt(FLT_MAX).
        scale = self.ew(peak, self.scalar(math.sqrt(eps), rank, trt.float32), _EW.MAX)
        scaled = self.ew(xf, scale, _EW.DIV)
        scaled_eps = self.ew(
            self.ew(self.scalar(eps, rank, trt.float32), scale, _EW.DIV), scale, _EW.DIV
        )
        mean = self.net.add_reduce(
            self.ew(scaled, scaled, _EW.PROD), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        denom = self.unary(self.ew(mean, scaled_eps, _EW.SUM), trt.UnaryOperation.SQRT)
        normalized = self.ew(scaled, denom, _EW.DIV)
        shape = [1] * rank
        shape[axis] = gamma.shape[0]
        affine = self.cast(self.const(gamma, tuple(shape)), trt.float32)
        return self.cast(self.ew(normalized, affine, _EW.PROD), x.dtype)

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


def _last_row(g: _Graph, rows: trt.ITensor, width: int) -> trt.ITensor:
    shape = g.net.add_shape(rows).get_output(0)
    one_row = g.const(np.array([1, width], dtype=np.int64))
    start = g.ew(shape, one_row, _EW.SUB)
    layer = g.net.add_slice(rows, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rope_tables(cfg: GraniteMoeConfig, positions: int) -> tuple[np.ndarray, np.ndarray]:
    steps = np.arange(0, cfg.head_dim, 2, dtype=np.float32) / np.float32(cfg.head_dim)
    inv_freq = np.float32(1) / np.power(np.float32(cfg.rope_theta), steps)
    angle = np.arange(positions, dtype=np.float32)[:, None] * inv_freq[None, :]
    return np.cos(angle), np.sin(angle)


def _attention(g, cfg, weights, prefix, normed, caches, mask, positions, tables):
    heads = cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads
    width = cfg.head_dim
    q, k, v = (
        g.weight_product(normed, weights, f"{prefix}.{name}")
        for name in ("q_proj", "k_proj", "v_proj")
    )
    q = _rope(g, q, heads, width, tables, positions, width)
    k = g.cast(_rope(g, k, kv_heads, width, tables, positions, width), g.work)
    v = g.cast(v, g.work)
    keys = g.net.add_concatenation([caches[0], k])
    values = g.net.add_concatenation([caches[1], v])
    keys.axis = values.axis = 0

    # Keep grouped keys and values compact, broadcasting each across its query group.
    q = g.reshape(_rows_to_heads(g, q, heads, width), (kv_heads, heads // kv_heads, -1, width))
    keys = g.reshape(
        _rows_to_heads(g, keys.get_output(0), kv_heads, width), (kv_heads, 1, -1, width)
    )
    values = g.reshape(
        _rows_to_heads(g, values.get_output(0), kv_heads, width), (kv_heads, 1, -1, width)
    )
    q = g.ew(q, g.scalar(cfg.attention_multiplier, 4, trt.float32), _EW.PROD)
    scores = g.matmul(q, keys, _TRANSPOSE, fp32=True)
    # Select masked scores directly, so a large masked score cannot survive a fixed penalty.
    permitted = g.ew(mask, g.scalar(0.0, 4, trt.float32), _EW.EQUAL)
    masked = g.net.add_select(permitted, scores, g.scalar(float("-inf"), 4, trt.float32))
    probabilities = g.net.add_softmax(masked.get_output(0))
    probabilities.axes = 1 << 3
    context = g.matmul(probabilities.get_output(0), values, _NONE, fp32=True)
    context = _heads_to_rows(g, g.reshape(context, (1, heads, -1, width)), cfg.hidden_size)
    return g.weight_product(context, weights, f"{prefix}.o_proj"), k, v


def _moe(g, cfg, weights, prefix, x):
    experts = cfg.num_local_experts
    inner = cfg.intermediate_size
    logits = g.linear(x, weights[f"{prefix}.router"], fp32=True)
    selected = g.net.add_topk(logits, trt.TopKOperation.MAX, cfg.num_experts_per_tok, 1 << 1)
    softmax = g.net.add_softmax(selected.get_output(0))
    softmax.axes = 1 << 1
    expert_ids = g.const(np.arange(experts, dtype=np.int32).reshape(1, 1, experts))
    chosen = g.ew(g.reshape(selected.get_output(1), (0, 0, 1)), expert_ids, _EW.EQUAL)
    probabilities = g.reshape(softmax.get_output(0), (0, 0, 1))
    zero = g.scalar(0.0, 3, trt.float32)
    sparse = g.net.add_select(chosen, probabilities, zero).get_output(0)
    dense = g.net.add_reduce(sparse, trt.ReduceOperation.SUM, 1 << 1, keep_dims=False).get_output(0)

    # Packed checkpoint projection order is [gate, up]. The expert dimension
    # broadcasts over the input rather than replicating activations or weights.
    packed = g.weight_product(
        g.reshape(x, (1, -1, cfg.hidden_size)), weights, f"{prefix}.expert_in"
    )
    projected = g.reshape(packed, (experts, -1, 2, inner))
    pick_gate = g.const(np.array(0, dtype=np.int32), ())
    pick_up = g.const(np.array(1, dtype=np.int32), ())
    gate = g.net.add_gather(projected, pick_gate, 2).get_output(0)
    up = g.net.add_gather(projected, pick_up, 2).get_output(0)
    expert_hidden = g.ew(g.silu(gate), up, _EW.PROD)
    expert_out = g.weight_product(expert_hidden, weights, f"{prefix}.expert_out")
    routing = g.net.add_shuffle(dense)
    routing.first_transpose = trt.Permutation([1, 0])
    routing.reshape_dims = (0, 0, 1)
    route = routing.get_output(0)
    active = g.ew(route, zero, _EW.GREATER)
    selected_output = g.net.add_select(active, expert_out, zero).get_output(0)
    return g.net.add_reduce(
        g.ew(selected_output, route, _EW.PROD), trt.ReduceOperation.SUM, 1, keep_dims=False
    ).get_output(0)


def _residual(g, hidden, update, scale):
    delta = g.ew(update, g.scalar(scale, 2, trt.float32), _EW.PROD)
    return g.cast(g.ew(g.cast(hidden, trt.float32), delta, _EW.SUM), g.work)


def define_network(
    network: trt.INetworkDefinition,
    cfg: GraniteMoeConfig,
    weights: GraniteMoeWeights,
    max_cache: int,
    quant=None,
) -> _Graph:
    """Populate the network and retain its weights until serialization.

    ``quant`` (a ``quantization.QuantContext``) makes the listed products FP8.
    """
    work = trt.bfloat16 if weights.storage == BF16 else trt.float32
    g = _Graph(network, work, quant)
    w = weights.tensors
    token_ids = network.add_input("token_id", trt.int32, (-1,))
    positions = g.reshape(network.add_input("position_id", trt.int32, (-1,)), (1, -1))
    mask = _mask_4d(g, network.add_input("attention_mask", trt.float32, (-1, -1)))
    tables = tuple(g.const(table) for table in _rope_tables(cfg, max_cache))
    embed = g.const(w["embed"])
    hidden = network.add_gather(embed, token_ids, 0).get_output(0)
    hidden = g.cast(
        g.ew(
            g.cast(hidden, trt.float32),
            g.scalar(cfg.embedding_multiplier, 2, trt.float32),
            _EW.PROD,
        ),
        work,
    )
    for index in range(cfg.num_hidden_layers):
        prefix = f"layer.{index}"
        caches = tuple(
            network.add_input(
                layer_tensor_name(f"cache_{kind}", index), work, (max_cache, cfg.kv_width)
            )
            for kind in ("k", "v")
        )
        normed = g.rms_norm(hidden, w[f"{prefix}.input_norm"], cfg.rms_norm_eps, 1)
        update, key, value = _attention(g, cfg, w, prefix, normed, caches, mask, positions, tables)
        hidden = _residual(g, hidden, update, cfg.residual_multiplier)
        normed = g.rms_norm(hidden, w[f"{prefix}.post_attn_norm"], cfg.rms_norm_eps, 1)
        update = _moe(g, cfg, w, prefix, normed)
        hidden = _residual(g, hidden, update, cfg.residual_multiplier)
        for kind, tensor in (("k", key), ("v", value)):
            tensor.name = layer_tensor_name(f"present_{kind}", index)
            network.mark_output(tensor)

    hidden = g.rms_norm(_last_row(g, hidden, cfg.hidden_size), w["final_norm"], cfg.rms_norm_eps, 1)
    head = embed if cfg.tie_word_embeddings else g.const(w["lm_head"])
    logits = g.weight_matmul(hidden, head, _TRANSPOSE)
    logits = g.ew(logits, g.scalar(cfg.logits_scaling, 2, trt.float32), _EW.DIV)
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
