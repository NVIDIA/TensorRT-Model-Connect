# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned TensorRT graph operations for HunyuanVideo 1.5 engines.

Every engine is strongly typed, with INT32 ``input_ids`` for the Qwen2.5-VL text
and Glyph ByT5 encoders and FP32 for all other inputs and outputs. The Qwen2.5-VL
text encoder, 3D video transformer, and 3D causal VAE decoder run in BF16 with
FP32 normalization statistics and FP32 activations; the Glyph ByT5 encoder runs
in FP32 throughout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

BF16 = trt.bfloat16
FP32 = trt.float32

# Finite additive mask value for excluded attention keys so BF16/FP32 scores stay finite.
MASKED_SCORE = -1.0e9


@dataclass
class Graph:
    """A TensorRT network plus host arrays keeping constant memory alive until serialization."""

    builder: trt.Builder
    network: trt.INetworkDefinition
    config: trt.IBuilderConfig
    compute: trt.DataType = BF16
    anchors: list[np.ndarray] = field(default_factory=list)


def create_graph(
    *,
    verbose: bool,
    workspace_bytes: int,
    optimization_level: int,
    compute: trt.DataType = BF16,
) -> Graph:
    """Create a strongly typed TensorRT network and builder config."""
    if compute not in (BF16, FP32):
        raise ValueError(f"unsupported compute type {compute}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    config.clear_flag(trt.BuilderFlag.TF32)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    return Graph(builder=builder, network=network, config=config, compute=compute)


def serialize(graph: Graph, label: str) -> trt.IHostMemory:
    """Serialize the TensorRT network while ``graph`` still owns its constant storage."""
    plan = graph.builder.build_serialized_network(graph.network, graph.config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build the HunyuanVideo 1.5 {label} engine")
    return plan


def shape_of(tensor: trt.ITensor) -> tuple[int, ...]:
    return tuple(int(dim) for dim in tensor.shape)


def constant(graph: Graph, values: np.ndarray) -> trt.ITensor:
    """Add a constant in NumPy float32, int32, int64, or bool."""
    array = np.ascontiguousarray(values)
    if array.dtype not in (np.float32, np.int32, np.int64, np.bool_):
        raise TypeError(f"unsupported constant dtype {array.dtype}")
    graph.anchors.append(array)
    return graph.network.add_constant(array.shape, trt.Weights(array)).get_output(0)


def bf16_array(values: np.ndarray) -> np.ndarray:
    """Return a contiguous BF16 array, preserving stored BF16 weights without re-rounding."""
    array = np.asarray(values)
    if array.dtype != ml_dtypes.bfloat16:
        array = array.astype(np.float32).astype(ml_dtypes.bfloat16)
    return np.ascontiguousarray(array)


def compute_array(graph: Graph, values: np.ndarray) -> np.ndarray:
    if graph.compute == BF16:
        return bf16_array(values)
    return np.ascontiguousarray(np.asarray(values).astype(np.float32))


def compute_weights(graph: Graph, values: np.ndarray) -> trt.Weights:
    array = compute_array(graph, values)
    graph.anchors.append(array)
    return trt.Weights(graph.compute, array.ctypes.data, array.size)


def constant_compute(graph: Graph, values: np.ndarray) -> trt.ITensor:
    array = compute_array(graph, values)
    graph.anchors.append(array)
    weights = trt.Weights(graph.compute, array.ctypes.data, array.size)
    return graph.network.add_constant(array.shape, weights).get_output(0)


def cast(graph: Graph, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
    if tensor.dtype == dtype:
        return tensor
    return graph.network.add_cast(tensor, dtype).get_output(0)


def scalar(graph: Graph, value: float, like: trt.ITensor) -> trt.ITensor:
    shape = (1,) * len(like.shape)
    if like.dtype == FP32:
        return constant(graph, np.full(shape, value, dtype=np.float32))
    if like.dtype == graph.compute:
        return constant_compute(graph, np.full(shape, value, dtype=np.float32))
    raise TypeError(f"unsupported scalar dtype {like.dtype}")


def reshape(graph: Graph, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
    layer = graph.network.add_shuffle(tensor)
    layer.reshape_dims = dims
    return layer.get_output(0)


def transpose(graph: Graph, tensor: trt.ITensor, permutation: tuple[int, ...]) -> trt.ITensor:
    layer = graph.network.add_shuffle(tensor)
    layer.first_transpose = trt.Permutation(list(permutation))
    return layer.get_output(0)


def slice_axis(
    graph: Graph, tensor: trt.ITensor, axis: int, start: int, length: int, stride: int = 1
) -> trt.ITensor:
    dims = shape_of(tensor)
    starts = [0] * len(dims)
    sizes = list(dims)
    strides = [1] * len(dims)
    starts[axis] = start
    sizes[axis] = length
    strides[axis] = stride
    return graph.network.add_slice(tensor, tuple(starts), tuple(sizes), tuple(strides)).get_output(
        0
    )


def concat(graph: Graph, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
    layer = graph.network.add_concatenation(tensors)
    layer.axis = axis
    return layer.get_output(0)


def pad_replicate_axis(
    graph: Graph, tensor: trt.ITensor, axis: int, pad_before: int, pad_after: int
) -> trt.ITensor:
    """Exact ``F.pad(..., mode='replicate')`` along one static axis via clamped gather."""
    if pad_before == 0 and pad_after == 0:
        return tensor
    dim = int(tensor.shape[axis])
    if dim <= 0:
        raise ValueError(f"pad_replicate_axis expects positive static dimension, got {dim}")
    indices = np.clip(np.arange(-pad_before, dim + pad_after, dtype=np.int32), 0, dim - 1)
    return graph.network.add_gather(tensor, constant(graph, indices), axis).get_output(0)


def _elementwise(graph: Graph, left, right, operation) -> trt.ITensor:
    return graph.network.add_elementwise(left, right, operation).get_output(0)


def add(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.SUM)


def sub(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.SUB)


def mul(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.PROD)


def div(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.DIV)


def maximum(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.MAX)


def minimum(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.MIN)


def add_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return add(graph, tensor, scalar(graph, value, tensor))


def mul_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return mul(graph, tensor, scalar(graph, value, tensor))


def clamp(graph: Graph, tensor: trt.ITensor, low: float, high: float) -> trt.ITensor:
    lower = maximum(graph, tensor, scalar(graph, low, tensor))
    return minimum(graph, lower, scalar(graph, high, tensor))


def silu(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    fp32 = cast(graph, tensor, FP32)
    sigmoid = graph.network.add_activation(fp32, trt.ActivationType.SIGMOID).get_output(0)
    return cast(graph, mul(graph, fp32, sigmoid), tensor.dtype)


def tanh(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    return graph.network.add_activation(tensor, trt.ActivationType.TANH).get_output(0)


def gelu_tanh(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`` in FP32."""
    dtype = tensor.dtype
    tensor = cast(graph, tensor, FP32)
    cube = mul(graph, mul(graph, tensor, tensor), tensor)
    inner = add(graph, tensor, mul_scalar(graph, cube, 0.044715))
    gate = add_scalar(graph, tanh(graph, mul_scalar(graph, inner, math.sqrt(2.0 / math.pi))), 1.0)
    return cast(graph, mul(graph, mul_scalar(graph, tensor, 0.5), gate), dtype)


def gelu_erf(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """Exact ``0.5 * x * (1 + erf(x / sqrt(2)))`` in FP32."""
    dtype = tensor.dtype
    fp32 = cast(graph, tensor, FP32)
    scaled = mul_scalar(graph, fp32, 2.0**-0.5)
    erf = graph.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    return cast(graph, mul(graph, mul_scalar(graph, fp32, 0.5), add_scalar(graph, erf, 1.0)), dtype)


def linear(
    graph: Graph, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
) -> trt.ITensor:
    """``tensor @ weight.T (+ bias)`` for a weight stored ``[out, in]``."""
    out_features, in_features = weight.shape
    rank = len(tensor.shape)
    if int(tensor.shape[-1]) != in_features:
        raise ValueError(f"linear expects {in_features} input features, got {tensor.shape[-1]}")
    lead = (1,) * (rank - 2)
    rhs = constant_compute(graph, weight.reshape(*lead, out_features, in_features))
    result = graph.network.add_matrix_multiply(
        cast(graph, tensor, graph.compute),
        trt.MatrixOperation.NONE,
        rhs,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    if bias is not None:
        result = add(graph, result, constant_compute(graph, np.asarray(bias).reshape(*lead, 1, -1)))
    return result


def _rms_normalize_fp32(graph: Graph, tensor_fp32: trt.ITensor, eps: float) -> trt.ITensor:
    """Overflow-safe ``x / sqrt(mean(x^2, last axis) + eps)`` in FP32."""
    axis = len(tensor_fp32.shape) - 1
    abs_x = graph.network.add_unary(tensor_fp32, trt.UnaryOperation.ABS).get_output(0)
    max_abs = graph.network.add_reduce(
        abs_x, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
    ).get_output(0)
    scale = maximum(graph, max_abs, scalar(graph, 1.0, max_abs))
    inv_scale = graph.network.add_unary(scale, trt.UnaryOperation.RECIP).get_output(0)
    scaled = mul(graph, tensor_fp32, inv_scale)
    mean_sq = graph.network.add_reduce(
        mul(graph, scaled, scaled), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
    ).get_output(0)
    eps_scaled = mul_scalar(graph, mul(graph, inv_scale, inv_scale), eps)
    rms = graph.network.add_unary(add(graph, mean_sq, eps_scaled), trt.UnaryOperation.SQRT)
    return div(graph, scaled, rms.get_output(0))


def rms_norm(graph: Graph, tensor: trt.ITensor, gamma: np.ndarray, eps: float) -> trt.ITensor:
    """RMSNorm over the last axis: FP32 statistics, then ``gamma`` in the compute type."""
    normalized = _rms_normalize_fp32(graph, cast(graph, tensor, FP32), eps)
    shape = (1,) * (len(tensor.shape) - 1) + (-1,)
    return mul(
        graph,
        cast(graph, normalized, graph.compute),
        constant_compute(graph, np.asarray(gamma).reshape(shape)),
    )


def rms_norm_fp32_scale(
    graph: Graph, tensor: trt.ITensor, scale: np.ndarray, eps: float
) -> trt.ITensor:
    """RMSNorm whose statistics and ``scale`` product both run in FP32."""
    normalized = _rms_normalize_fp32(graph, cast(graph, tensor, FP32), eps)
    shape = (1,) * (len(tensor.shape) - 1) + (-1,)
    scaled = mul(
        graph, normalized, constant(graph, np.asarray(scale, dtype=np.float32).reshape(shape))
    )
    return cast(graph, scaled, graph.compute)


def channel_rms_norm_5d(
    graph: Graph, tensor: trt.ITensor, gamma: np.ndarray, eps: float = 1e-12
) -> trt.ITensor:
    """``F.normalize(x.float(), dim=1, eps=1e-12) * sqrt(C) * gamma`` for 5D ``[B, C, T, H, W]``."""
    channels = int(tensor.shape[1])
    x_fp32 = cast(graph, tensor, FP32)
    abs_x = graph.network.add_unary(x_fp32, trt.UnaryOperation.ABS).get_output(0)
    max_abs = graph.network.add_reduce(
        abs_x, trt.ReduceOperation.MAX, 1 << 1, keep_dims=True
    ).get_output(0)
    safe_max = maximum(graph, max_abs, scalar(graph, eps, max_abs))
    scaled = div(graph, x_fp32, safe_max)
    sum_sq = graph.network.add_reduce(
        mul(graph, scaled, scaled), trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
    ).get_output(0)
    unit_norm = graph.network.add_unary(sum_sq, trt.UnaryOperation.SQRT).get_output(0)
    floor = div(graph, scalar(graph, eps, safe_max), safe_max)
    eff_norm = maximum(graph, unit_norm, floor)
    normalized = div(graph, scaled, eff_norm)
    weight = np.asarray(gamma, dtype=np.float32).reshape(1, channels, 1, 1, 1) * math.sqrt(channels)
    return cast(graph, mul(graph, normalized, constant(graph, weight)), graph.compute)


def layer_norm(graph: Graph, tensor: trt.ITensor, eps: float) -> trt.ITensor:
    """Affine-free LayerNorm over the last axis with FP32 statistics."""
    tensor_fp32 = cast(graph, tensor, FP32)
    rank = len(tensor.shape)
    width = int(tensor.shape[-1])
    shape = (1,) * (rank - 1) + (width,)
    ones = constant(graph, np.ones(shape, dtype=np.float32))
    zeros = constant(graph, np.zeros(shape, dtype=np.float32))
    layer = graph.network.add_normalization(tensor_fp32, ones, zeros, 1 << (rank - 1))
    layer.epsilon = eps
    return cast(graph, layer.get_output(0), graph.compute)


def attention(
    graph: Graph,
    query: trt.ITensor,
    key: trt.ITensor,
    value: trt.ITensor,
    *,
    causal: bool = False,
    mask: trt.ITensor | None = None,
    scale: bool = True,
) -> trt.ITensor:
    """Scaled dot-product attention on ``[1, heads, sequence, head_dim]`` tensors."""
    if causal and mask is not None:
        raise ValueError("causal attention does not take an explicit mask")
    head_dim = int(query.shape[-1])
    scaled = mul_scalar(graph, query, 1.0 / math.sqrt(head_dim)) if scale else query
    layer = graph.network.add_attention(
        scaled, key, value, trt.AttentionNormalizationOp.SOFTMAX, causal
    )
    layer.decomposable = True
    if mask is not None:
        layer.mask = cast(graph, mask, query.dtype)
    return layer.get_output(0)


def conv3d(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    padding: tuple[int, int, int] = (0, 0, 0),
) -> trt.ITensor:
    """Stride-1 3D convolution for ``[out, in, kt, kh, kw]`` weights."""
    out_channels, _, kt, kh, kw = weight.shape
    layer = graph.network.add_convolution_nd(
        cast(graph, tensor, graph.compute),
        num_output_maps=out_channels,
        kernel_shape=(kt, kh, kw),
        kernel=compute_weights(graph, weight),
        bias=compute_weights(graph, bias) if bias is not None else trt.Weights(),
    )
    layer.padding_nd = padding
    return layer.get_output(0)
