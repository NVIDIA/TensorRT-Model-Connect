# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned TensorRT graph operations for the JoyImage engines.

Every engine is a strongly typed network with FP32 inputs and outputs. Linear layers, convolutions,
activations, residuals and attention run in the graph's compute type: BF16, the checkpoint's own
precision. Normalisation statistics and the transformer's rotary rotation run in FP32, as the
reference modules do.

A graph created with FP32 as its compute type is the same network without BF16 rounding. The
family's parity tests build it to compare the graphs with the reference modules to FP32 accuracy;
bundles are always built in BF16.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

BF16 = trt.bfloat16
FP32 = trt.float32


@dataclass
class Graph:
    """A TensorRT network plus the host arrays its constants point into."""

    builder: trt.Builder
    network: trt.INetworkDefinition
    config: trt.IBuilderConfig
    # Type of weights, activations and attention: BF16, or FP32 for the parity oracle.
    compute: trt.DataType = BF16
    # TensorRT reads constant storage through raw pointers until the plan is serialised.
    anchors: list[np.ndarray] = field(default_factory=list)


def create_graph(
    *,
    verbose: bool,
    workspace_bytes: int,
    optimization_level: int,
    compute: trt.DataType = BF16,
) -> Graph:
    """Create a strongly typed network and its builder configuration."""
    if compute not in (BF16, FP32):
        raise ValueError(f"unsupported compute type {compute}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    # TF32 would round the inputs of FP32 matrix products and convolutions to 10 bits.
    config.clear_flag(trt.BuilderFlag.TF32)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    return Graph(builder=builder, network=network, config=config, compute=compute)


def serialize(graph: Graph, label: str) -> trt.IHostMemory:
    """Build the plan; the caller writes it out while ``graph`` is still alive."""
    plan = graph.builder.build_serialized_network(graph.network, graph.config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build the JoyImage {label} engine")
    return plan


def shape_of(tensor: trt.ITensor) -> tuple[int, ...]:
    return tuple(int(dim) for dim in tensor.shape)


# ---------------------------------------------------------------------------
# Constants and casts
# ---------------------------------------------------------------------------


def constant(graph: Graph, values: np.ndarray) -> trt.ITensor:
    """Add a constant in the array's own NumPy dtype (float32, int32, int64 or bool)."""
    array = np.ascontiguousarray(values)
    if array.dtype not in (np.float32, np.int32, np.int64, np.bool_):
        raise TypeError(f"unsupported constant dtype {array.dtype}")
    graph.anchors.append(array)
    return graph.network.add_constant(array.shape, trt.Weights(array)).get_output(0)


def bf16_array(values: np.ndarray) -> np.ndarray:
    """Return a contiguous BF16 array; BF16 checkpoints pass through without rounding."""
    array = np.asarray(values)
    if array.dtype != ml_dtypes.bfloat16:
        array = array.astype(np.float32).astype(ml_dtypes.bfloat16)
    return np.ascontiguousarray(array)


def compute_array(graph: Graph, values: np.ndarray) -> np.ndarray:
    """Return ``values`` as a contiguous array of the graph's compute type."""
    if graph.compute == BF16:
        return bf16_array(values)
    return np.ascontiguousarray(np.asarray(values).astype(np.float32))


def constant_compute(graph: Graph, values: np.ndarray) -> trt.ITensor:
    """Add a constant of the graph's compute type."""
    array = compute_array(graph, values)
    graph.anchors.append(array)
    weights = trt.Weights(graph.compute, array.ctypes.data, array.size)
    return graph.network.add_constant(array.shape, weights).get_output(0)


def cast(graph: Graph, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
    if tensor.dtype == dtype:
        return tensor
    return graph.network.add_cast(tensor, dtype).get_output(0)


def scalar(graph: Graph, value: float, like: trt.ITensor) -> trt.ITensor:
    """A broadcastable scalar constant with the rank and dtype of ``like``."""
    shape = (1,) * len(like.shape)
    if like.dtype == FP32:
        return constant(graph, np.full(shape, value, dtype=np.float32))
    if like.dtype == graph.compute:
        return constant_compute(graph, np.full(shape, value, dtype=np.float32))
    raise TypeError(f"unsupported scalar dtype {like.dtype}")


# ---------------------------------------------------------------------------
# Shape manipulation
# ---------------------------------------------------------------------------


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
    """Static slice of ``length`` elements along one axis."""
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


# ---------------------------------------------------------------------------
# Elementwise math
# ---------------------------------------------------------------------------


def _elementwise(graph: Graph, left, right, operation) -> trt.ITensor:
    return graph.network.add_elementwise(left, right, operation).get_output(0)


def add(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.SUM)


def sub(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.SUB)


def mul(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.PROD)


def add_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return add(graph, tensor, scalar(graph, value, tensor))


def mul_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return mul(graph, tensor, scalar(graph, value, tensor))


def silu(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    fp32 = cast(graph, tensor, FP32)
    sigmoid = graph.network.add_activation(fp32, trt.ActivationType.SIGMOID).get_output(0)
    return cast(graph, mul(graph, fp32, sigmoid), tensor.dtype)


def tanh(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    return graph.network.add_activation(tensor, trt.ActivationType.TANH).get_output(0)


def gelu_tanh(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))``."""
    fp32 = cast(graph, tensor, FP32)
    # tanh has saturated at these bounds, so the cubic cannot overflow for
    # representable inputs. The final product retains the original value.
    bounded = clamp(graph, fp32, -10.0, 10.0)
    cube = mul(graph, mul(graph, bounded, bounded), bounded)
    inner = add(graph, bounded, mul_scalar(graph, cube, 0.044715))
    gate = add_scalar(graph, tanh(graph, mul_scalar(graph, inner, math.sqrt(2.0 / math.pi))), 1.0)
    return cast(graph, mul(graph, mul_scalar(graph, fp32, 0.5), gate), tensor.dtype)


def clamp(graph: Graph, tensor: trt.ITensor, low: float, high: float) -> trt.ITensor:
    lower = _elementwise(graph, tensor, scalar(graph, low, tensor), trt.ElementWiseOperation.MAX)
    return _elementwise(graph, lower, scalar(graph, high, tensor), trt.ElementWiseOperation.MIN)


# ---------------------------------------------------------------------------
# Linear layers and normalisation
# ---------------------------------------------------------------------------


def linear(
    graph: Graph, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
) -> trt.ITensor:
    """``tensor @ weight.T (+ bias)`` for a checkpoint weight stored ``[out, in]``."""
    out_features, in_features = weight.shape
    rank = len(tensor.shape)
    if int(tensor.shape[-1]) != in_features:
        raise ValueError(f"linear expects {in_features} input features, got {tensor.shape[-1]}")
    tensor = cast(graph, tensor, graph.compute)
    kernel = compute_array(graph, weight).T
    if bias is not None:
        # Add the bias as a dot-product term. A separate FP32 bias layer
        # interrupts the cast-MatMul-cast pattern, promoting stored weights.
        padding = 32 - in_features % 32
        augmented = np.zeros((in_features + padding, out_features), dtype=kernel.dtype)
        augmented[:in_features] = kernel
        augmented[in_features] = bias
        kernel = augmented
        tail = np.zeros((*shape_of(tensor)[:-1], padding), dtype=np.float32)
        tail[..., 0] = 1.0
        tensor = concat(graph, [tensor, constant_compute(graph, tail)], rank - 1)
    lead = (1,) * (rank - 2)
    rhs = constant_compute(
        graph,
        kernel.reshape(*lead, int(tensor.shape[-1]), out_features),
    )
    lhs = cast(graph, tensor, FP32)
    result = graph.network.add_matrix_multiply(
        lhs, trt.MatrixOperation.NONE, cast(graph, rhs, FP32), trt.MatrixOperation.NONE
    ).get_output(0)
    return cast(graph, result, graph.compute)


def linear_fp8(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None,
    input_scale: float,
) -> trt.ITensor:
    """FP8 (e4m3) ``tensor @ weight.T (+ bias)`` with a static per-tensor activation scale.

    The weight is quantized here with the scale ``max(abs(weight)) / 448``. Both operands
    are dequantized to BF16, so TensorRT runs one FP8 GEMM that writes BF16; the bias is
    added in BF16.
    """
    from .quantization import quantize_fp8_weight

    if graph.compute != BF16:
        raise ValueError("FP8 projections need a BF16 graph")
    if not math.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("FP8 activation scale must be positive and finite")
    out_features, in_features = weight.shape
    rank = len(tensor.shape)
    if int(tensor.shape[-1]) != in_features:
        raise ValueError(f"linear expects {in_features} input features, got {tensor.shape[-1]}")
    network = graph.network
    quantized, weight_scale = quantize_fp8_weight(weight)
    graph.anchors.append(quantized)
    activation_scale = constant(graph, np.asarray(input_scale, dtype=np.float32))
    activation = network.add_quantize(cast(graph, tensor, BF16), activation_scale, trt.fp8)
    activation = network.add_dequantize(activation.get_output(0), activation_scale, BF16)
    stored = network.add_constant(
        (1,) * (rank - 2) + (out_features, in_features),
        trt.Weights(trt.fp8, quantized.ctypes.data, quantized.size),
    ).get_output(0)
    kernel = network.add_dequantize(
        stored, constant(graph, np.asarray(weight_scale, dtype=np.float32)), BF16
    )
    result = network.add_matrix_multiply(
        activation.get_output(0),
        trt.MatrixOperation.NONE,
        kernel.get_output(0),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    if bias is not None:
        result = add(
            graph, result, constant_compute(graph, np.reshape(bias, (1,) * (rank - 1) + (-1,)))
        )
    return result


def div(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _elementwise(graph, left, right, trt.ElementWiseOperation.DIV)


def norm_scale(graph: Graph, values: trt.ITensor, axes: int, threshold: float = 1.0):
    """Bound the values before a squared reduction, preserving ordinary inputs."""
    magnitude = graph.network.add_unary(values, trt.UnaryOperation.ABS).get_output(0)
    largest = graph.network.add_reduce(magnitude, trt.ReduceOperation.MAX, axes, True).get_output(0)
    relative = div(graph, largest, scalar(graph, threshold, largest))
    scale = _elementwise(
        graph, relative, scalar(graph, 1.0, relative), trt.ElementWiseOperation.MAX
    )
    return div(graph, values, scale), scale


def rms_norm(graph: Graph, tensor: trt.ITensor, gamma: np.ndarray, eps: float) -> trt.ITensor:
    """RMSNorm over the last axis: FP32 statistics, then ``gamma`` in the compute type."""
    axes = 1 << (len(tensor.shape) - 1)
    scaled, scale = norm_scale(graph, cast(graph, tensor, FP32), axes)
    mean = graph.network.add_reduce(
        mul(graph, scaled, scaled), trt.ReduceOperation.AVG, axes, True
    ).get_output(0)
    epsilon = div(graph, scalar(graph, math.sqrt(eps), scale), scale)
    variance = add(graph, mean, mul(graph, epsilon, epsilon))
    root = graph.network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
    normalized = div(graph, scaled, root)
    shape = (1,) * (len(tensor.shape) - 1) + (-1,)
    return mul(
        graph,
        cast(graph, normalized, graph.compute),
        constant_compute(graph, np.asarray(gamma).reshape(shape)),
    )


def layer_norm(
    graph: Graph,
    tensor: trt.ITensor,
    eps: float,
    weight: np.ndarray | None = None,
    bias: np.ndarray | None = None,
) -> trt.ITensor:
    """LayerNorm over the last axis with FP32 statistics and affine arithmetic."""
    tensor_fp32 = cast(graph, tensor, FP32)
    rank = len(tensor.shape)
    width = int(tensor.shape[-1])
    shape = (1,) * (rank - 1) + (width,)
    scale = np.ones(shape, dtype=np.float32) if weight is None else weight.reshape(shape)
    shift = np.zeros(shape, dtype=np.float32) if bias is None else bias.reshape(shape)
    axes = 1 << (rank - 1)
    # The rescaling only applies where the original epsilon is negligible
    # at the input dtype. It prevents overflow inside LayerNorm's reductions.
    scaled, _ = norm_scale(graph, tensor_fp32, axes, threshold=2.0**40)
    layer = graph.network.add_normalization(
        scaled,
        constant(graph, scale.astype(np.float32)),
        constant(graph, shift.astype(np.float32)),
        axes,
    )
    layer.epsilon = eps
    return cast(graph, layer.get_output(0), graph.compute)


# ---------------------------------------------------------------------------
# Attention and convolution
# ---------------------------------------------------------------------------


def attention(
    graph: Graph,
    query: trt.ITensor,
    key: trt.ITensor,
    value: trt.ITensor,
    *,
    causal: bool = False,
    mask: trt.ITensor | None = None,
) -> trt.ITensor:
    """Scaled dot-product attention on ``[1, heads, sequence, head_dim]`` tensors.

    TensorRT's attention layer applies no score scaling, so the query is pre-scaled by
    ``1 / sqrt(head_dim)``. ``mask`` is a boolean mask broadcastable to the scores; ``True``
    keeps a key. TensorRT runs a boolean key mask inside its fused attention kernel, while an
    additive float mask made it compute every score matrix explicitly.
    """
    if causal and mask is not None:
        raise ValueError("causal attention does not take an explicit mask")
    if mask is not None and mask.dtype != trt.bool:
        raise TypeError("attention masks must be boolean")
    head_dim = int(query.shape[-1])
    scaled = mul_scalar(graph, query, 1.0 / math.sqrt(head_dim))
    layer = graph.network.add_attention(
        scaled, key, value, trt.AttentionNormalizationOp.SOFTMAX, causal
    )
    layer.decomposable = True
    if mask is not None:
        layer.mask = mask
    return layer.get_output(0)


def conv2d(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    padding: int = 0,
    stride: int = 1,
    post_padding: int | None = None,
) -> trt.ITensor:
    """2D convolution with a checkpoint kernel stored ``[out, in, kh, kw]``."""
    out_channels, in_channels, kernel_h, kernel_w = weight.shape
    layer = graph.network.add_convolution_nd(
        cast(graph, cast(graph, tensor, graph.compute), FP32),
        num_output_maps=out_channels,
        kernel_shape=(kernel_h, kernel_w),
        kernel=trt.Weights(),
        bias=trt.Weights(),
    )
    kernel = constant_compute(graph, weight.reshape(out_channels, in_channels, kernel_h, kernel_w))
    layer.set_input(1, cast(graph, kernel, FP32))
    if bias is not None:
        layer.set_input(2, constant(graph, np.asarray(bias, dtype=np.float32)))
    trailing = padding if post_padding is None else post_padding
    layer.pre_padding = (padding, padding)
    layer.post_padding = (trailing, trailing)
    layer.stride_nd = (stride, stride)
    return cast(graph, layer.get_output(0), graph.compute)


def upsample_nearest_2x(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """Nearest-neighbour 2x upsampling of ``[1, C, H, W]``: output ``i`` reads input ``i // 2``."""
    batch, channels, height, width = shape_of(tensor)
    layer = graph.network.add_resize(tensor)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.shape = (batch, channels, height * 2, width * 2)
    return layer.get_output(0)
