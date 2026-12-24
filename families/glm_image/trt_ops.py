# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned strongly typed TensorRT graph primitives for GLM-Image.

Activations (SiLU, GELU), normalizations (RMSNorm, LayerNorm, GroupNorm), and
rotary embeddings run their math in FP32 to prevent BF16/FP16 overflow,
underflow, or rounding drift, while linear layers, convolutions, and fused
attention run in the graph's compute dtype (BF16 or FP32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import BinaryIO

import ml_dtypes
import numpy as np
import tensorrt as trt

BF16 = trt.bfloat16
FP32 = trt.float32
DTYPES = {"bf16": BF16, "fp32": FP32}

# Finite additive mask for excluded attention keys so BF16/FP32 scores never produce NaN.
MASKED_SCORE = -1.0e9


@dataclass
class Graph:
    """One strongly typed TensorRT network plus the host arrays anchored until build."""

    builder: trt.Builder
    network: trt.INetworkDefinition
    config: trt.IBuilderConfig
    compute: trt.DataType = BF16
    anchors: list[np.ndarray] = field(default_factory=list)


def create_graph(
    *,
    verbose: bool,
    workspace_bytes: int | None = None,
    optimization_level: int = 3,
    compute: trt.DataType = BF16,
) -> Graph:
    if compute not in (BF16, FP32):
        raise ValueError(f"unsupported compute dtype {compute}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    if workspace_bytes is not None:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    # Clear TF32 so FP32 paths keep full 24-bit mantissa precision.
    config.clear_flag(trt.BuilderFlag.TF32)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    return Graph(builder=builder, network=network, config=config, compute=compute)


def add_profile(
    graph: Graph,
    shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
) -> None:
    profile = graph.builder.create_optimization_profile()
    for name, (low, opt, high) in shapes.items():
        profile.set_shape(name, low, opt, high)
    graph.config.add_optimization_profile(profile)


def serialize(graph: Graph, label: str) -> trt.IHostMemory:
    plan = graph.builder.build_serialized_network(graph.network, graph.config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the glm_image {label} engine")
    return plan


def write_plan(graph: Graph, label: str, destination: BinaryIO) -> None:
    plan = serialize(graph, label)
    destination.write(memoryview(plan))


def shape_of(tensor: trt.ITensor) -> tuple[int, ...]:
    return tuple(int(dim) for dim in tensor.shape)


def constant(graph: Graph, values: np.ndarray) -> trt.ITensor:
    """Add a constant preserving scalar (0-d) arrays and NumPy dtype."""
    array = np.asarray(values)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    if array.dtype not in (np.float32, np.int32, np.int64, np.bool_):
        raise TypeError(f"unsupported constant dtype {array.dtype}")
    graph.anchors.append(array)
    return graph.network.add_constant(array.shape, trt.Weights(array)).get_output(0)


def indices(graph: Graph, values) -> trt.ITensor:
    """Add an int32 constant without promoting 0-d scalars to rank 1."""
    array = np.asarray(values, dtype=np.int32)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    graph.anchors.append(array)
    return graph.network.add_constant(array.shape, trt.Weights(array)).get_output(0)


def bf16_array(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype != ml_dtypes.bfloat16:
        array = array.astype(np.float32).astype(ml_dtypes.bfloat16)
    return np.ascontiguousarray(array)


def compute_array(graph: Graph, values: np.ndarray) -> np.ndarray:
    if graph.compute == BF16:
        return bf16_array(values)
    return np.ascontiguousarray(np.asarray(values, dtype=np.float32))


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


def reshape(
    graph: Graph,
    tensor: trt.ITensor,
    dims: tuple[int, ...],
    *,
    first_transpose: tuple[int, ...] | None = None,
    second_transpose: tuple[int, ...] | None = None,
) -> trt.ITensor:
    layer = graph.network.add_shuffle(tensor)
    if first_transpose is not None:
        layer.first_transpose = trt.Permutation(list(first_transpose))
    layer.reshape_dims = dims
    if second_transpose is not None:
        layer.second_transpose = trt.Permutation(list(second_transpose))
    return layer.get_output(0)


def transpose(graph: Graph, tensor: trt.ITensor, permutation: tuple[int, ...]) -> trt.ITensor:
    layer = graph.network.add_shuffle(tensor)
    layer.first_transpose = trt.Permutation(list(permutation))
    return layer.get_output(0)


def concat(graph: Graph, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
    layer = graph.network.add_concatenation(tensors)
    layer.axis = axis
    return layer.get_output(0)


def gather(graph: Graph, tensor: trt.ITensor, idx: trt.ITensor, axis: int) -> trt.ITensor:
    return graph.network.add_gather(tensor, idx, axis).get_output(0)


def slice_static(
    graph: Graph,
    tensor: trt.ITensor,
    start: tuple[int, ...],
    size: tuple[int, ...],
    stride: tuple[int, ...] | None = None,
) -> trt.ITensor:
    strides = stride if stride is not None else (1,) * len(start)
    return graph.network.add_slice(tensor, start, size, strides).get_output(0)


def shape_tensor(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    return graph.network.add_shape(tensor).get_output(0)


def dim_size(graph: Graph, tensor: trt.ITensor, axis: int) -> trt.ITensor:
    """Return a 1-element int64 tensor holding ``tensor.shape[axis]``."""
    return graph.network.add_slice(shape_tensor(graph, tensor), (axis,), (1,), (1,)).get_output(0)


def last_row(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """Select the final row ``[1, D]`` of a dynamic ``[S, D]`` tensor."""
    rows = dim_size(graph, tensor, 0)
    one = constant(graph, np.ones((1,), dtype=np.int64))
    idx = sub(graph, rows, one)
    return gather(graph, tensor, idx, 0)


def _ew(
    graph: Graph, left: trt.ITensor, right: trt.ITensor, op: trt.ElementWiseOperation
) -> trt.ITensor:
    return graph.network.add_elementwise(left, right, op).get_output(0)


def add(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _ew(graph, left, right, trt.ElementWiseOperation.SUM)


def sub(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _ew(graph, left, right, trt.ElementWiseOperation.SUB)


def mul(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _ew(graph, left, right, trt.ElementWiseOperation.PROD)


def div(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _ew(graph, left, right, trt.ElementWiseOperation.DIV)


def add_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return add(graph, tensor, scalar(graph, value, tensor))


def mul_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return mul(graph, tensor, scalar(graph, value, tensor))


def silu(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """SiLU computed in FP32 and cast back to ``tensor.dtype``."""
    wide = cast(graph, tensor, FP32)
    sig = graph.network.add_activation(wide, trt.ActivationType.SIGMOID).get_output(0)
    return cast(graph, mul(graph, wide, sig), tensor.dtype)


def gelu_erf(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """Exact erf GELU computed in FP32 and cast back to ``tensor.dtype``."""
    wide = cast(graph, tensor, FP32)
    out = graph.network.add_activation(wide, trt.ActivationType.GELU_ERF).get_output(0)
    return cast(graph, out, tensor.dtype)


def gelu_tanh(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """Tanh-approximated GELU (gelu_new / gelu-approximate) computed in FP32."""
    wide = cast(graph, tensor, FP32)
    cube = mul(graph, mul(graph, wide, wide), wide)
    inner = add(graph, wide, mul_scalar(graph, cube, 0.044715))
    scaled = mul_scalar(graph, inner, math.sqrt(2.0 / math.pi))
    tanh_val = graph.network.add_activation(scaled, trt.ActivationType.TANH).get_output(0)
    gate = add_scalar(graph, tanh_val, 1.0)
    out = mul(graph, mul_scalar(graph, wide, 0.5), gate)
    return cast(graph, out, tensor.dtype)


def linear(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> trt.ITensor:
    """``tensor @ weight.T (+ bias)`` for checkpoint weight ``[out, in]``."""
    out_features, in_features = weight.shape
    rank = len(tensor.shape)
    if int(tensor.shape[-1]) != in_features:
        raise ValueError(f"linear expects {in_features} input features, got {tensor.shape[-1]}")
    lead = (1,) * (rank - 2)
    w_t = np.ascontiguousarray(compute_array(graph, weight).T).reshape(
        *lead, in_features, out_features
    )
    rhs = constant_compute(graph, w_t)
    prod = graph.network.add_matrix_multiply(
        cast(graph, tensor, graph.compute),
        trt.MatrixOperation.NONE,
        rhs,
        trt.MatrixOperation.NONE,
    ).get_output(0)
    if bias is not None:
        b = constant_compute(graph, np.asarray(bias).reshape(*lead, 1, out_features))
        prod = add(graph, prod, b)
    return prod


def fp8_weight(graph: Graph, weight: np.ndarray, rank: int) -> trt.ITensor:
    """e4m3 constant of ``weight`` ``[out, in]`` (per-tensor scale ``amax / 448``) -> BF16 Dequantize.

    The result can feed several :func:`fp8_linear` calls that share the weight.
    """
    from .quantization import quantize_fp8_weight

    if graph.compute != BF16:
        raise ValueError("FP8 projections need a BF16 graph")
    out_features, in_features = weight.shape
    quantized, weight_scale = quantize_fp8_weight(weight)
    lead = (1,) * (rank - 2)
    stored = np.ascontiguousarray(quantized.reshape(*lead, out_features, in_features)).view(
        np.uint8
    )
    graph.anchors.append(stored)
    constant_fp8 = graph.network.add_constant(
        stored.shape, trt.Weights(trt.fp8, stored.ctypes.data, stored.size)
    ).get_output(0)
    return graph.network.add_dequantize(
        constant_fp8, _scale_constant(graph, weight_scale), BF16
    ).get_output(0)


def fp8_linear(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray | trt.ITensor,
    bias: np.ndarray | None,
    input_scale: float,
) -> trt.ITensor:
    """FP8 ``tensor @ weight.T (+ bias)``: static per-tensor activation scale, e4m3 weight.

    ``activation -> Quantize -> Dequantize`` and ``FP8 weight -> Dequantize`` feed one MatMul
    that TensorRT runs as an FP8 GEMM; both Dequantize layers output BF16. ``weight`` is the
    checkpoint ``[out, in]`` array or a shared :func:`fp8_weight` tensor.
    """
    rank = len(tensor.shape)
    rhs = fp8_weight(graph, weight, rank) if isinstance(weight, np.ndarray) else weight
    out_features, in_features = (int(dim) for dim in rhs.shape[-2:])
    if len(rhs.shape) != rank:
        raise ValueError(f"FP8 weight rank {len(rhs.shape)} does not match input rank {rank}")
    if int(tensor.shape[-1]) != in_features:
        raise ValueError(f"linear expects {in_features} input features, got {tensor.shape[-1]}")
    scale = _scale_constant(graph, input_scale)
    activation = graph.network.add_quantize(cast(graph, tensor, BF16), scale, trt.fp8).get_output(0)
    activation = graph.network.add_dequantize(activation, scale, BF16).get_output(0)
    prod = graph.network.add_matrix_multiply(
        activation, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    if bias is not None:
        lead = (1,) * (rank - 2)
        b = constant_compute(graph, np.asarray(bias).reshape(*lead, 1, out_features))
        prod = add(graph, prod, b)
    return prod


def _scale_constant(graph: Graph, value: float) -> trt.ITensor:
    """0-d BF16 Quantize / Dequantize scale."""
    return constant_compute(graph, np.array(value, dtype=np.float32))


def rms_norm(graph: Graph, tensor: trt.ITensor, weight: np.ndarray, eps: float) -> trt.ITensor:
    """RMSNorm matching GlmImageRMSNorm and T5LayerNorm: FP32 variance/rsqrt, cast before weight."""
    rank = len(tensor.shape)
    wide = cast(graph, tensor, FP32)
    sq = mul(graph, wide, wide)
    mean = graph.network.add_reduce(sq, trt.ReduceOperation.AVG, 1 << (rank - 1), True).get_output(
        0
    )
    denom = graph.network.add_unary(
        add_scalar(graph, mean, eps), trt.UnaryOperation.SQRT
    ).get_output(0)
    normed = cast(graph, div(graph, wide, denom), tensor.dtype)
    shape = (1,) * (rank - 1) + (weight.shape[0],)
    scale = (
        constant_compute(graph, np.asarray(weight).reshape(shape))
        if tensor.dtype == graph.compute
        else constant(graph, np.asarray(weight, dtype=np.float32).reshape(shape))
    )
    return mul(graph, normed, scale)


def layer_norm_no_affine(graph: Graph, tensor: trt.ITensor, eps: float) -> trt.ITensor:
    """LayerNorm over the last axis without learned parameters; FP32 statistics."""
    rank = len(tensor.shape)
    wide = cast(graph, tensor, FP32)
    mean = graph.network.add_reduce(
        wide, trt.ReduceOperation.AVG, 1 << (rank - 1), True
    ).get_output(0)
    centered = sub(graph, wide, mean)
    var = graph.network.add_reduce(
        mul(graph, centered, centered), trt.ReduceOperation.AVG, 1 << (rank - 1), True
    ).get_output(0)
    denom = graph.network.add_unary(
        add_scalar(graph, var, eps), trt.UnaryOperation.SQRT
    ).get_output(0)
    return cast(graph, div(graph, centered, denom), tensor.dtype)


def group_norm(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    num_groups: int,
    eps: float = 1e-6,
) -> trt.ITensor:
    """GroupNorm for static ``[1, C, H, W]`` computed in FP32."""
    batch, channels, height, width = shape_of(tensor)
    if channels % num_groups != 0:
        raise ValueError(f"channels={channels} not divisible by num_groups={num_groups}")
    per_group = channels // num_groups
    wide = cast(graph, tensor, FP32)
    grouped = reshape(graph, wide, (batch, num_groups, per_group * height * width))
    mean = graph.network.add_reduce(grouped, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    centered = sub(graph, grouped, mean)
    var = graph.network.add_reduce(
        mul(graph, centered, centered), trt.ReduceOperation.AVG, 1 << 2, True
    ).get_output(0)
    denom = graph.network.add_unary(
        add_scalar(graph, var, eps), trt.UnaryOperation.SQRT
    ).get_output(0)
    normed = reshape(graph, div(graph, centered, denom), (batch, channels, height, width))
    w = constant(graph, np.asarray(weight, dtype=np.float32).reshape(1, channels, 1, 1))
    b = constant(graph, np.asarray(bias, dtype=np.float32).reshape(1, channels, 1, 1))
    return cast(graph, add(graph, mul(graph, normed, w), b), tensor.dtype)


def repeat_heads(graph: Graph, tensor: trt.ITensor, groups: int) -> trt.ITensor:
    """Expand ``[1, kv_heads, S, D]`` to ``[1, kv_heads * groups, S, D]``."""
    if groups == 1:
        return tensor
    _, kv_heads, _, head_dim = shape_of(tensor)
    expanded = reshape(graph, tensor, (1, kv_heads, 1, -1, head_dim))
    repeated = concat(graph, [expanded] * groups, 2)
    return reshape(graph, repeated, (1, kv_heads * groups, -1, head_dim))


def attention(
    graph: Graph,
    query: trt.ITensor,
    key: trt.ITensor,
    value: trt.ITensor,
    *,
    causal: bool = False,
    mask: trt.ITensor | None = None,
) -> trt.ITensor:
    """Scaled dot-product attention on ``[1, heads, S, D]``; query is pre-scaled before QK^T."""
    if causal and mask is not None:
        raise ValueError("causal attention does not accept an explicit mask")
    head_dim = int(query.shape[-1])
    scaled_q = mul_scalar(graph, query, 1.0 / math.sqrt(head_dim))
    layer = graph.network.add_attention(
        scaled_q, key, value, trt.AttentionNormalizationOp.SOFTMAX, causal
    )
    if layer is None:
        raise RuntimeError("TensorRT refused add_attention")
    layer.decomposable = True
    if mask is not None:
        layer.mask = cast(graph, mask, query.dtype)
    return layer.get_output(0)


def t5_attention_fp32(
    graph: Graph,
    query: trt.ITensor,
    key: trt.ITensor,
    value: trt.ITensor,
    position_bias: trt.ITensor,
) -> trt.ITensor:
    """Unscaled FP32 T5 attention: ``softmax(Q @ K^T + position_bias) @ V``."""
    q32 = cast(graph, query, FP32)
    k32 = cast(graph, key, FP32)
    v32 = cast(graph, value, FP32)
    scores = graph.network.add_matrix_multiply(
        q32, trt.MatrixOperation.NONE, k32, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    scores = add(graph, scores, cast(graph, position_bias, FP32))
    sm = graph.network.add_softmax(scores)
    sm.axes = 1 << 3
    weights = sm.get_output(0)
    return graph.network.add_matrix_multiply(
        weights, trt.MatrixOperation.NONE, v32, trt.MatrixOperation.NONE
    ).get_output(0)


def conv2d(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    padding: int = 0,
) -> trt.ITensor:
    out_channels, _, kh, kw = weight.shape
    layer = graph.network.add_convolution_nd(
        cast(graph, tensor, graph.compute),
        num_output_maps=out_channels,
        kernel_shape=(kh, kw),
        kernel=compute_weights(graph, weight),
        bias=compute_weights(graph, bias) if bias is not None else trt.Weights(),
    )
    layer.padding_nd = (padding, padding)
    return layer.get_output(0)


def upsample_nearest_2x(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    batch, channels, height, width = shape_of(tensor)
    layer = graph.network.add_resize(tensor)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.shape = (batch, channels, height * 2, width * 2)
    return layer.get_output(0)
