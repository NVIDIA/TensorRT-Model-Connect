# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one CPM-Ant plan (fp16 or FP32) for prefill and cached continuation."""

from __future__ import annotations

import math
import sys

import numpy as np
import tensorrt as trt

from .checkpoint import Config
from .positions import relative_buckets
from .quantization import AMAX_PREFIX, input_names, quantize_weight

# Tactic-selection points; any length up to the capacity is valid.
PREFILL_TOKENS_OPTIMUM = 64
ACTIVE_KEY_ROWS_OPTIMUM = 256
# A masked score; its probability is exactly zero after the softmax.
_MASKED_SCORE = -math.inf
# The fp16 graph uses a finite masked score, far below any score this model produces:
# TensorRT 11.5 computes the fp16 attention wrongly when it is -inf.
_FP16_MASKED_SCORE = -30000.0
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


class _Network:
    """Network-building helpers; keeps every host constant alive until serialization.

    ``dtype`` is the GEMM, attention-product and KV-cache type. The residual stream,
    the norms, the position bias and the softmax stay FP32 in every precision.
    """

    def __init__(
        self,
        network: trt.INetworkDefinition,
        precision: str = "fp32",
        input_scales: dict[str, float] | None = None,
        observe: bool = False,
    ) -> None:
        self.network = network
        self.dtype, self.np_dtype = PRECISIONS[precision]
        self._arrays: list[np.ndarray] = []
        # FP8 projections: static input scale per projection input (see quantization.py).
        self.input_scales = input_scales or {}
        # Report the largest absolute value of every projection input as an engine output.
        self.observe = observe
        self.quantized: set[str] = set()

    def constant(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays.append(array)
        return self.network.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def scalar(self, value: float, rank: int, dtype=np.float32) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def weight(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        """A weight constant in the network's compute type."""
        return self.constant(np.asarray(values).astype(self.np_dtype, copy=False), shape)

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

    def linear(self, tensor: trt.ITensor, weight: np.ndarray) -> trt.ITensor:
        return self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, self.weight(weight), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def projection_input(self, tensor: trt.ITensor, name: str) -> trt.ITensor:
        """The input of the projections that share ``name``: observed, or FP8 Quantize/Dequantize."""
        if self.observe:
            magnitude = self.network.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
            reduced = self.network.add_reduce(magnitude, trt.ReduceOperation.MAX, 0b11, True)
            amax = self.cast(reduced.get_output(0), trt.float32)
            amax.name = AMAX_PREFIX + name
            self.network.mark_output(amax)
        scale = self.input_scales.get(name)
        if scale is None:
            return tensor
        self.quantized.add(name)
        scale = self.scalar(scale, 1, np.float16)
        quantized = self.network.add_quantize(tensor, scale, trt.DataType.FP8).get_output(0)
        return self.network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def projection(self, tensor: trt.ITensor, weight: np.ndarray, name: str) -> trt.ITensor:
        """``tensor`` (from ``projection_input``) times ``weight``; FP8 if ``name`` has a scale."""
        if name not in self.input_scales:
            return self.linear(tensor, weight)
        packed, weight_scale = quantize_weight(weight)
        self._arrays.append(packed)
        fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        constant = self.network.add_constant(packed.shape, fp8).get_output(0)
        dequantized = self.network.add_dequantize(
            constant, self.scalar(weight_scale, 1, np.float16), trt.float16
        ).get_output(0)
        return self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, dequantized, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def rms_norm(self, tensor: trt.ITensor, weight: np.ndarray, eps: float) -> trt.ITensor:
        """FP32 residual rows -> normalized rows in the compute type."""
        # CPM-Ant computes the square and mean in FP32.
        squared = self.mul(tensor, tensor)
        variance = self.network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 1, True)
        shifted = self.add(variance.get_output(0), self.scalar(eps, 2))
        deviation = self.network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(tensor, deviation, trt.ElementWiseOperation.DIV)
        return self.cast(self.mul(normalized, self.constant(weight, (1, -1))), self.dtype)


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
    """The first ``len(key_positions)`` rows of a ``[1, heads, C, D]`` cache."""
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


def _attention(
    net: _Network,
    config: Config,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
    position_bias: trt.ITensor,
) -> trt.ITensor:
    """Prefix attention of ``[1, H, Sq, D]`` queries over ``[1, H, R, D]`` cache rows."""
    mask, valid_rows = masks
    zero = net.scalar(0.0, 4, net.np_dtype)
    # Rows past the valid length may hold stale or never-written data; zero them so
    # that a masked row cannot carry NaN into the probability-weighted sum.
    keys = net.network.add_select(valid_rows, keys, zero).get_output(0)
    values = net.network.add_select(valid_rows, values, zero).get_output(0)
    scores = net.network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, keys, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    scores = net.cast(scores, trt.float32)
    # The reference divides the scores by sqrt(head_dim) before masking; so does this graph.
    scores = net.binary(
        scores, net.scalar(math.sqrt(config.dim_head), 4), trt.ElementWiseOperation.DIV
    )
    scores = net.add(scores, position_bias)
    masked = _MASKED_SCORE if net.dtype == trt.float32 else _FP16_MASKED_SCORE
    scores = net.network.add_select(mask, scores, net.scalar(masked, 4)).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 3
    probabilities = net.cast(softmax.get_output(0), net.dtype)
    return net.network.add_matrix_multiply(
        probabilities, trt.MatrixOperation.NONE, values, trt.MatrixOperation.NONE
    ).get_output(0)


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _integer(net: _Network, value: int, rank: int) -> trt.ITensor:
    return net.constant(np.full((1,) * rank, value, dtype=np.int32))


def _position_bias(
    net: _Network,
    config: Config,
    table: np.ndarray,
    capacity: int,
    position_id: trt.ITensor,
    key_positions: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    network = net.network
    ew = trt.ElementWiseOperation
    queries = net.reshape(position_id, (-1, 1))
    keys = net.reshape(key_positions, (1, -1))
    # CPM-Ant uses segment 0 on its trained prefix and segment 2 on user tokens.
    segments = []
    for positions in (queries, keys):
        is_prompt = net.binary(positions, _integer(net, config.prompt_length, 2), ew.LESS)
        segment = network.add_select(is_prompt, _integer(net, 0, 2), _integer(net, 2, 2))
        segments.append(segment.get_output(0))
    query_segment, key_segment = segments
    same = net.binary(query_segment, key_segment, ew.EQUAL)
    cross = net.add(
        _integer(net, config.position_bias_num_buckets, 2),
        net.add(net.mul(query_segment, _integer(net, config.segment_types, 2)), key_segment),
    )
    relative = net.add(net.binary(keys, queries, ew.SUB), _integer(net, capacity - 1, 2))
    signed = network.add_gather(net.constant(relative_buckets(config, capacity)), relative, 0)
    bucket = network.add_select(same, signed.get_output(0), cross).get_output(0)
    bias = network.add_gather(net.constant(table), bucket, 0).get_output(0)
    return query_segment, _add_batch_dim(net, bias, config.num_attention_heads)


def _add_batch_dim(net: _Network, bias: trt.ITensor, heads: int) -> trt.ITensor:
    network = net.network
    shape = network.add_shape(bias).get_output(0)
    rows = network.add_slice(shape, (0,), (2,), (1,)).get_output(0)
    dimensions = network.add_concatenation(
        [
            net.constant(np.array([1], dtype=np.int64)),
            rows,
            net.constant(np.array([heads], dtype=np.int64)),
        ]
    )
    dimensions.axis = 0
    layout = network.add_shuffle(bias)
    layout.set_input(1, dimensions.get_output(0))
    layout.second_transpose = (0, 3, 1, 2)
    return layout.get_output(0)


def _block(
    net: _Network,
    config: Config,
    weights: dict[str, np.ndarray],
    index: int,
    hidden: trt.ITensor,
    caches: tuple[trt.ITensor, trt.ITensor],
    cache_write_indices: trt.ITensor,
    key_positions: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
    position_bias: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    prefix = f"encoder.layers.{index}."
    attention_prefix = prefix + "self_att.self_attention."
    ffn_prefix = prefix + "ffn.ffn."
    normal = net.rms_norm(
        hidden, weights[prefix + "self_att.layernorm_before_attention.weight"], config.eps
    )
    group = attention_prefix + "project_qkv"
    normal = net.projection_input(normal, group)
    query, key, value = (
        _rows_to_heads(
            net,
            net.projection(normal, weights[attention_prefix + name + ".weight"], group),
            config.num_attention_heads,
            config.dim_head,
        )
        for name in ("project_q", "project_k", "project_v")
    )
    updates = []
    for cache, rows in zip(caches, (key, value)):
        update = net.network.add_kv_cache_update(
            cache, rows, cache_write_indices, trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not create the CPM-Ant KV cache update")
        updates.append(update.get_output(0))
    active_keys, active_values = [_active_rows(net, cache, key_positions) for cache in updates]
    attended = _attention(net, config, query, active_keys, active_values, masks, position_bias)
    group = attention_prefix + "attention_out"
    projected = net.projection(
        net.projection_input(
            _heads_to_rows(net, attended, config.num_attention_heads * config.dim_head), group
        ),
        weights[group + ".weight"],
        group,
    )

    residual = net.add(hidden, net.cast(projected, trt.float32))
    normal = net.rms_norm(residual, weights[prefix + "ffn.layernorm_before_ffn.weight"], config.eps)
    group = ffn_prefix + "w_in"
    normal = net.projection_input(normal, group)
    gate = net.projection(normal, weights[ffn_prefix + "w_in.w_0.weight"], group)
    gate = net.network.add_activation(gate, trt.ActivationType.GELU_ERF).get_output(0)
    up = net.projection(normal, weights[ffn_prefix + "w_in.w_1.weight"], group)
    group = ffn_prefix + "w_out"
    output = net.projection(
        net.projection_input(net.mul(gate, up), group), weights[group + ".weight"], group
    )
    return net.add(residual, net.cast(output, trt.float32)), updates[0], updates[1]


def build_engine(
    config: Config,
    weights: dict[str, np.ndarray],
    *,
    capacity: int,
    verbose: bool,
    precision: str = "fp32",
    input_scales: dict[str, float] | None = None,
    observe: bool = False,
) -> bytes:
    """Build both profiles using the same weight constants.

    ``input_scales`` (FP8 projections, see quantization.py) and ``observe`` (an engine
    that also outputs the largest input of every projection) need ``precision="fp16"``.
    """
    if (input_scales or observe) and precision != "fp16":
        raise ValueError("CPM-Ant FP8 quantization and its calibration build in fp16")
    if input_scales and not set(input_scales) <= set(input_names(config.num_hidden_layers)):
        raise ValueError("CPM-Ant FP8 input scales do not match the transformer projections")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    if input_scales:
        # Detailed layer information shows the FP8 GEMMs in the engine inspector.
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    net = _Network(network, precision, input_scales, observe)
    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    cache_write_indices = network.add_input("cache_write_indices", trt.int32, (1,))
    key_value_lengths = network.add_input("key_value_lengths", trt.int32, (1,))
    key_positions = network.add_input("key_positions", trt.int32, (-1,))
    cache_shape = (1, config.num_attention_heads, capacity, config.dim_head)
    for optimum, maximum in ((min(PREFILL_TOKENS_OPTIMUM, capacity), capacity), (1, 1)):
        profile = builder.create_optimization_profile()
        for name in ("token_id", "position_id"):
            profile.set_shape(name, (1,), (optimum,), (maximum,))
        profile.set_shape(
            "key_positions", (1,), (min(ACTIVE_KEY_ROWS_OPTIMUM, capacity),), (capacity,)
        )
        builder_config.add_optimization_profile(profile)

    # A prefill (including every user token) is bidirectional. Decode has
    # one query and sees all committed keys plus its own key.
    valid_rows = net.binary(
        net.reshape(key_positions, (1, 1, -1, 1)),
        net.reshape(key_value_lengths, (1, 1, 1, 1)),
        trt.ElementWiseOperation.LESS,
    )
    mask = net.reshape(valid_rows, (1, 1, 1, -1))
    segments, position_bias = _position_bias(
        net,
        config,
        weights["position_bias.relative_attention_bias"],
        capacity,
        position_id,
        key_positions,
    )
    token_table = net.weight(weights["input_embedding.weight"])
    segment_table = net.constant(weights["segment_embedding.weight"])
    hidden = net.add(
        net.cast(network.add_gather(token_table, token_id, 0).get_output(0), trt.float32),
        network.add_gather(segment_table, net.reshape(segments, (-1,)), 0).get_output(0),
    )
    for index in range(config.num_hidden_layers):
        caches = tuple(
            network.add_input(f"cache_{kind}_{index}", net.dtype, cache_shape)
            for kind in ("k", "v")
        )
        hidden, key, value = _block(
            net,
            config,
            weights,
            index,
            hidden,
            caches,
            cache_write_indices,
            key_positions,
            (mask, valid_rows),
            position_bias,
        )
        for kind, present in (("k", key), ("v", value)):
            present.name = f"present_{kind}_{index}"
            network.mark_output(present)

    hidden = net.rms_norm(
        _last_row(net, hidden, config.hidden_size),
        weights["encoder.output_layernorm.weight"],
        config.eps,
    )
    logits = net.cast(net.linear(hidden, weights["lm_head.weight"]), trt.float32)
    logits.name = "logits"
    network.mark_output(logits)
    if net.quantized != set(net.input_scales):
        raise ValueError("CPM-Ant FP8 input scales do not match the transformer projections")
    if verbose:
        print(f"[trtmc build] cpmant {precision} engine: cache={capacity}", file=sys.stderr)
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("CPM-Ant engine build failed")
    return bytes(plan)
