# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Cohere decoder with shared prefill and decode weights.

FP16 weights feed FP16 GEMMs; normalization statistics, rotary arithmetic,
attention probabilities, the parallel residual stream and logits stay in FP32.
An FP8 build runs the decoder projections as FP8 GEMMs (see ``quantization``).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np
import tensorrt as trt

from .config import CohereConfig
from .quantization import FP8_E4M3_MAX, SCALE_FLOOR, FP8Weight
from .rope import rope_tables
from .weights import FP16, CohereWeights, LayerWeights

# Each prefill call reads every weight once, so wider chunks shorten long prompts;
# the profile's optimum also sets the tuned shape, so wider is slower for short ones.
PREFILL_CHUNK_TOKENS = 256
# Tactic-selection point for the active key rows; any count up to the capacity is valid.
ACTIVE_KEY_ROWS_OPTIMUM = 256
WORKSPACE_BYTES = 8 << 30
_MASKED_SCORE = float("-inf")


@dataclass(frozen=True)
class _FP8Input:
    """A projection input divided by its run-time scale and rounded to FP8."""

    values: trt.ITensor  # FP32 holding e4m3 values
    scale: trt.ITensor  # FP32, one value broadcast over the input rows
    dtype: trt.DataType  # dtype of the projection output


class _Network:
    """Network-building helpers; keeps every host constant alive until serialization."""

    def __init__(self, network: trt.INetworkDefinition, *, fp8: bool = False) -> None:
        self.network = network
        self.fp8 = fp8
        self._arrays: list[np.ndarray] = []

    def constant(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        # np.ascontiguousarray would turn a 0-d shape input into shape (1,); copy only if needed.
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays.append(array)
        weights = trt.Weights(array)
        layer = self.network.add_constant(array.shape, weights)
        return layer.get_output(0)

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
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def projection_input(self, tensor: trt.ITensor) -> trt.ITensor | _FP8Input:
        """The input of the projections that read ``tensor``; an FP8 build quantizes it once.

        The scale ``s = max(max(abs(tensor)) / 448, 2**-24)`` covers the rows of the current
        call. TensorRT runs a native FP8 GEMM only for build-time Quantize and Dequantize
        scales, so the input is divided by ``s`` and quantized with scale 1, and ``linear``
        multiplies the FP32 GEMM output by ``s``.
        """
        if not self.fp8:
            return tensor
        rank = len(tensor.shape)
        magnitude = self.network.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
        amax = self.network.add_reduce(
            magnitude, trt.ReduceOperation.MAX, (1 << rank) - 1, True
        ).get_output(0)
        scale = self.mul(self.cast(amax, trt.float32), self.scalar(1 / FP8_E4M3_MAX, rank))
        scale = self.binary(scale, self.scalar(SCALE_FLOOR, rank), trt.ElementWiseOperation.MAX)
        scaled = self.binary(tensor, self.cast(scale, tensor.dtype), trt.ElementWiseOperation.DIV)
        one = self.scalar(1.0, 1)
        quantized = self.network.add_quantize(scaled, one, trt.DataType.FP8).get_output(0)
        values = self.network.add_dequantize(quantized, one, trt.float32).get_output(0)
        return _FP8Input(values, scale, tensor.dtype)

    def linear(
        self, tensor: trt.ITensor | _FP8Input, weight: np.ndarray | FP8Weight
    ) -> trt.ITensor:
        if isinstance(weight, FP8Weight) != isinstance(tensor, _FP8Input):
            raise ValueError("Cohere FP8 weights need an FP8 projection input")
        if isinstance(weight, FP8Weight):
            rows, columns = weight.packed.shape
            self._arrays.append(weight.packed)
            packed = trt.Weights(trt.DataType.FP8, weight.packed.ctypes.data, rows * columns)
            constant = self.network.add_constant((rows, columns), packed).get_output(0)
            rhs = self.network.add_dequantize(
                constant, self.scalar(weight.scale, 1), trt.float32
            ).get_output(0)
            # FP32 output: the GEMM of the rescaled input can exceed the FP16 range.
            product = self.network.add_matrix_multiply(
                tensor.values, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            return self.cast(self.mul(product, tensor.scale), tensor.dtype)
        rhs = self.constant(weight)
        return self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def layer_norm(self, tensor: trt.ITensor, weight: np.ndarray, eps: float) -> trt.ITensor:
        """Bias-free ``weight * (x - mean) * rsqrt(var + eps)`` over the last axis in FP32."""
        rank = len(tensor.shape)
        axes = 1 << (rank - 1)
        x = self.cast(tensor, trt.float32)
        mean = self.network.add_reduce(x, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = self.binary(x, mean, trt.ElementWiseOperation.SUB)
        variance = self.network.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axes, True
        ).get_output(0)
        root = self.network.add_unary(
            self.add(variance, self.scalar(eps, rank)), trt.UnaryOperation.SQRT
        )
        normalized = self.binary(centered, root.get_output(0), trt.ElementWiseOperation.DIV)
        gamma = self.constant(weight.astype(np.float32), (1,) * (rank - 1) + (-1,))
        return self.cast(self.mul(normalized, gamma), trt.float16)


def _swiglu(net: _Network, gate: trt.ITensor, up: trt.ITensor) -> trt.ITensor:
    x = net.cast(gate, trt.float32)
    sigmoid = net.network.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
    return net.mul(net.cast(net.mul(x, sigmoid), trt.float16), up)


def _rows_to_heads(net: _Network, tensor: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """``[Sq, heads * D]`` -> ``[1, heads, Sq, D]``."""
    layer = net.network.add_shuffle(tensor)
    layer.reshape_dims = (1, -1, heads, head_dim)
    layer.second_transpose = (0, 2, 1, 3)
    return layer.get_output(0)


def _heads_to_rows(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    """``[1, heads, Sq, D]`` -> ``[Sq, heads * D]``."""
    layer = net.network.add_shuffle(tensor)
    layer.first_transpose = (0, 2, 1, 3)
    layer.reshape_dims = (-1, width)
    return layer.get_output(0)


def _active_rows(net: _Network, cache: trt.ITensor, key_positions: trt.ITensor) -> trt.ITensor:
    """The first ``len(key_positions)`` rows of a ``[1, Hkv, C, D]`` cache."""
    shape = net.network.add_shape(cache).get_output(0)
    leading = net.network.add_slice(shape, start=(0,), shape=(2,), stride=(1,)).get_output(0)
    trailing = net.network.add_slice(shape, start=(3,), shape=(1,), stride=(1,)).get_output(0)
    rows = net.network.add_shape(key_positions).get_output(0)
    size = net.network.add_concatenation([leading, rows, trailing])
    size.axis = 0
    layer = net.network.add_slice(
        cache, start=(0, 0, 0, 0), shape=(1, 1, 1, 1), stride=(1, 1, 1, 1)
    )
    layer.set_input(2, size.get_output(0))
    return layer.get_output(0)


def _attention_masks(
    net: _Network,
    token_id: trt.ITensor,
    cache_write_indices: trt.ITensor,
    key_value_lengths: trt.ITensor,
    key_positions: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    """BOOL causal mask ``[1, 1, 1, Sq, R]`` and active-row mask ``[1, 1, 1, R, 1]``."""
    network = net.network
    query_count = network.add_shape(token_id).get_output(0)
    query_iota = network.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    query_iota.set_input(0, query_count)
    query_iota.set_input(1, net.constant(np.array(0, dtype=np.int32)))
    query_iota.set_input(2, net.constant(np.array([1], dtype=np.int32)))
    # Query i sits at cache row write_index + i and may read rows <= that row.
    limits = net.add(
        net.add(query_iota.get_output(0), cache_write_indices),
        net.constant(np.array([1], dtype=np.int32)),
    )
    limits = net.reshape(limits, (1, 1, 1, -1, 1))
    keys = net.reshape(key_positions, (1, 1, 1, 1, -1))
    causal = net.binary(keys, limits, trt.ElementWiseOperation.LESS)
    active = net.binary(
        keys, net.reshape(key_value_lengths, (1, 1, 1, 1, 1)), trt.ElementWiseOperation.LESS
    )
    mask = net.binary(causal, active, trt.ElementWiseOperation.AND)
    rows = net.binary(
        net.reshape(key_positions, (1, 1, 1, -1, 1)),
        net.reshape(key_value_lengths, (1, 1, 1, 1, 1)),
        trt.ElementWiseOperation.LESS,
    )
    return mask, rows


def _attention_scores(
    net: _Network, query: trt.ITensor, keys: trt.ITensor, head_dim: int
) -> trt.ITensor:
    """Scale the widened query before accumulation to preserve the FP32 range."""
    scaled = net.mul(
        net.cast(query, trt.float32), net.scalar(1.0 / math.sqrt(head_dim), len(query.shape))
    )
    return net.network.add_matrix_multiply(
        scaled,
        trt.MatrixOperation.NONE,
        net.cast(keys, trt.float32),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)


def _attention(
    net: _Network,
    config: CohereConfig,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
) -> trt.ITensor:
    """Grouped-query attention of ``[1, H, Sq, D]`` queries over ``[1, Hkv, R, D]`` cache rows."""
    kv_heads, head_dim = config.num_key_value_heads, config.head_dim
    groups = config.num_attention_heads // kv_heads
    mask, active_rows = masks
    zero = net.cast(net.scalar(0.0, 5), trt.float16)
    # Rows past the valid length may hold stale or never-written data; zero them so
    # that masked rows cannot carry NaN into the probability-weighted sum.
    keys = net.network.add_select(
        active_rows, net.reshape(keys, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    values = net.network.add_select(
        active_rows, net.reshape(values, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    grouped = net.reshape(query, (1, kv_heads, groups, -1, head_dim))
    scores = _attention_scores(net, grouped, keys, head_dim)
    scores = net.network.add_select(mask, scores, net.scalar(_MASKED_SCORE, 5)).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 4
    context = net.network.add_matrix_multiply(
        softmax.get_output(0),
        trt.MatrixOperation.NONE,
        net.cast(values, trt.float32),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    return net.reshape(
        net.cast(context, trt.float16), (1, config.num_attention_heads, -1, head_dim)
    )


def _rope(
    net: _Network,
    tensor: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    positions: trt.ITensor,
    rotary_dim: int,
) -> trt.ITensor:
    """Interleaved rotation of adjacent feature pairs, computed in FP32."""
    layer = net.network.add_rotary_embedding(
        net.cast(tensor, trt.float32), cos, sin, True, rotary_dim
    )
    layer.set_input(3, positions)
    return net.cast(layer.get_output(0), trt.float16)


def _decoder_layer(
    net: _Network,
    config: CohereConfig,
    layer: LayerWeights,
    hidden: trt.ITensor,
    caches: tuple[trt.ITensor, trt.ITensor],
    io: dict[str, trt.ITensor],
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """``h + attention(LN(h)) + mlp(LN(h))`` with one shared input LayerNorm."""
    head_dim = config.head_dim
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    normed = net.projection_input(net.layer_norm(hidden, layer.input_norm, config.layer_norm_eps))
    query = _rows_to_heads(net, net.linear(normed, layer.q_proj), heads, head_dim)
    key = _rows_to_heads(net, net.linear(normed, layer.k_proj), kv_heads, head_dim)
    value = _rows_to_heads(net, net.linear(normed, layer.v_proj), kv_heads, head_dim)
    cos, sin, positions = io["rope_cos"], io["rope_sin"], io["rope_positions"]
    query = _rope(net, query, cos, sin, positions, head_dim)
    key = _rope(net, key, cos, sin, positions, head_dim)
    updates = []
    for cache, rows in zip(caches, (key, value)):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not create the Cohere KV-cache update")
        updates.append(update.get_output(0))
    active = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, config, query, active[0], active[1], io["masks"])
    attended = _heads_to_rows(net, context, config.attention_size)
    attention = net.linear(net.projection_input(attended), layer.o_proj)
    gate = net.linear(normed, layer.gate_proj)
    up = net.linear(normed, layer.up_proj)
    mlp = net.linear(net.projection_input(_swiglu(net, gate, up)), layer.down_proj)
    hidden = net.add(net.add(hidden, net.cast(attention, trt.float32)), net.cast(mlp, trt.float32))
    return hidden, updates[0], updates[1]


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def build_engine(
    config: CohereConfig,
    weights: CohereWeights,
    *,
    max_cache_length: int,
    verbose: bool,
) -> trt.IHostMemory:
    """Serialize one FP16 (or FP8) engine with native KV cache and two profiles."""
    if not 1 <= max_cache_length <= config.max_position_embeddings:
        raise ValueError("Cohere cache capacity must be within max_position_embeddings")
    dtype = trt.float16
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    fp8 = isinstance(weights.layers[0].q_proj, FP8Weight)
    if fp8:
        # Layer names and tactics let the plan inspector show the FP8 GEMMs.
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    net = _Network(network, fp8=fp8)

    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    cache_write_indices = network.add_input("cache_write_indices", trt.int32, (1,))
    key_value_lengths = network.add_input("key_value_lengths", trt.int32, (1,))
    key_positions = network.add_input("key_positions", trt.int32, (-1,))
    cache_shape = (1, config.num_key_value_heads, max_cache_length, config.head_dim)
    caches = [
        (
            network.add_input(f"cache_k_{index}", dtype, cache_shape),
            network.add_input(f"cache_v_{index}", dtype, cache_shape),
        )
        for index in range(config.num_hidden_layers)
    ]
    chunk = min(PREFILL_CHUNK_TOKENS, max_cache_length)
    for minimum, optimum, maximum in ((1, chunk, chunk), (1, 1, 1)):
        profile = builder.create_optimization_profile()
        for name in ("token_id", "position_id"):
            profile.set_shape(name, (minimum,), (optimum,), (maximum,))
        profile.set_shape(
            "key_positions",
            (1,),
            (min(ACTIVE_KEY_ROWS_OPTIMUM, max_cache_length),),
            (max_cache_length,),
        )
        builder_config.add_optimization_profile(profile)

    cos, sin = rope_tables(config, max_cache_length)
    io = {
        "cache_write_indices": cache_write_indices,
        "key_positions": key_positions,
        # Transformers rounds the FP32 tables to the activation dtype before the FP32 rotation.
        "rope_cos": net.constant(cos.astype(FP16).astype(np.float32)),
        "rope_sin": net.constant(sin.astype(FP16).astype(np.float32)),
        "rope_positions": net.reshape(position_id, (1, -1)),
        "masks": _attention_masks(
            net, token_id, cache_write_indices, key_value_lengths, key_positions
        ),
    }
    embedding = net.constant(weights.embedding)
    hidden = net.cast(network.add_gather(embedding, token_id, 0).get_output(0), trt.float32)
    presents = []
    for layer, layer_caches in zip(weights.layers, caches, strict=True):
        hidden, present_k, present_v = _decoder_layer(net, config, layer, hidden, layer_caches, io)
        presents.append((present_k, present_v))
    hidden = net.layer_norm(
        _last_row(net, hidden, config.hidden_size), weights.final_norm, config.layer_norm_eps
    )
    # The output projection is tied to the input embedding table.
    projected = network.add_matrix_multiply(
        hidden, trt.MatrixOperation.NONE, embedding, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    logits = net.mul(net.cast(projected, trt.float32), net.scalar(config.logit_scale, 2))
    logits.name = "logits"
    network.mark_output(logits)
    for index, (present_k, present_v) in enumerate(presents):
        present_k.name = f"present_k_{index}"
        present_v.name = f"present_v_{index}"
        network.mark_output(present_k)
        network.mark_output(present_v)

    if verbose:
        print(
            f"[trtmc build] cohere {'FP8' if fp8 else 'FP16'} engine: layers={config.num_hidden_layers} "
            f"hidden={config.hidden_size} cache={max_cache_length} prefill_chunk={chunk}",
            file=sys.stderr,
        )
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("Cohere engine build failed")
    return plan
