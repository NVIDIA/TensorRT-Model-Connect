# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned strongly-typed TensorRT graph helpers for Cohere ASR v2."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

BF16 = trt.bfloat16
FP32 = trt.float32
I32 = trt.int32
I64 = trt.int64
MASKED_SCORE = -1.0e30


@dataclass
class Graph:
    """A strongly-typed TensorRT network plus anchors keeping constant buffers alive."""

    builder: trt.Builder
    network: trt.INetworkDefinition
    config: trt.IBuilderConfig
    compute: trt.DataType = BF16
    anchors: list[np.ndarray] = field(default_factory=list)
    # FP8 projections (``quantization.CohereAsrV2QuantContext``), or None for an unquantized build.
    quant: object | None = None


_LOGGERS: dict[bool, trt.Logger] = {}


def _logger(verbose: bool) -> trt.Logger:
    if verbose not in _LOGGERS:
        _LOGGERS[verbose] = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    return _LOGGERS[verbose]


def create_graph(
    *,
    verbose: bool,
    workspace_bytes: int,
    optimization_level: int,
    compute: trt.DataType,
    quant: object | None = None,
) -> Graph:
    if compute not in (BF16, FP32):
        raise ValueError(f"cohere_asr_v2: unsupported compute dtype {compute}")
    builder = trt.Builder(_logger(verbose))
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    return Graph(builder=builder, network=network, config=config, compute=compute, quant=quant)


def serialize(graph: Graph, label: str) -> trt.IHostMemory:
    plan = graph.builder.build_serialized_network(graph.network, graph.config)
    if plan is None:
        raise RuntimeError(f"cohere_asr_v2: TensorRT failed to build {label} engine")
    return plan


def constant(graph: Graph, values: np.ndarray) -> trt.ITensor:
    shape = np.shape(values)
    array = np.ascontiguousarray(values)
    if array.dtype not in (np.float32, np.int32, np.int64, np.bool_):
        raise TypeError(f"cohere_asr_v2: unsupported constant dtype {array.dtype}")
    graph.anchors.append(array)
    return graph.network.add_constant(shape, trt.Weights(array)).get_output(0)


def compute_array(graph: Graph, values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if graph.compute == BF16:
        if array.dtype != ml_dtypes.bfloat16:
            array = array.astype(np.float32).astype(ml_dtypes.bfloat16)
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(array.astype(np.float32))


def compute_weights(graph: Graph, values: np.ndarray) -> trt.Weights:
    array = compute_array(graph, values)
    graph.anchors.append(array)
    return trt.Weights(graph.compute, array.ctypes.data, array.size)


def constant_compute(graph: Graph, values: np.ndarray) -> trt.ITensor:
    array = compute_array(graph, values)
    weights = compute_weights(graph, array)
    return graph.network.add_constant(array.shape, weights).get_output(0)


def constant_fp32(graph: Graph, values: np.ndarray) -> trt.ITensor:
    return constant(graph, np.asarray(values, dtype=np.float32))


def scalar_fp32(graph: Graph, value: float, rank: int) -> trt.ITensor:
    return constant(graph, np.full((1,) * rank, value, dtype=np.float32))


def scalar_compute(graph: Graph, value: float, rank: int) -> trt.ITensor:
    return constant_compute(graph, np.full((1,) * rank, value, dtype=np.float32))


def cast(graph: Graph, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
    if tensor.dtype == dtype:
        return tensor
    return graph.network.add_cast(tensor, dtype).get_output(0)


def reshape(graph: Graph, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
    layer = graph.network.add_shuffle(tensor)
    layer.reshape_dims = dims
    return layer.get_output(0)


def transpose(graph: Graph, tensor: trt.ITensor, perm: tuple[int, ...]) -> trt.ITensor:
    layer = graph.network.add_shuffle(tensor)
    layer.first_transpose = trt.Permutation(list(perm))
    return layer.get_output(0)


def shape_of(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    return graph.network.add_shape(tensor).get_output(0)


def dimension(graph: Graph, tensor: trt.ITensor, axis: int) -> trt.ITensor:
    return graph.network.add_slice(
        shape_of(graph, tensor), start=(axis,), shape=(1,), stride=(1,)
    ).get_output(0)


def concat(graph: Graph, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
    layer = graph.network.add_concatenation(tensors)
    layer.axis = axis
    return layer.get_output(0)


def elementwise(
    graph: Graph,
    op: trt.ElementWiseOperation,
    lhs: trt.ITensor,
    rhs: trt.ITensor,
) -> trt.ITensor:
    return graph.network.add_elementwise(lhs, rhs, op).get_output(0)


def unary(graph: Graph, op: trt.UnaryOperation, tensor: trt.ITensor) -> trt.ITensor:
    return graph.network.add_unary(tensor, op).get_output(0)


def select(
    graph: Graph,
    condition: trt.ITensor,
    then_val: trt.ITensor,
    else_val: trt.ITensor,
) -> trt.ITensor:
    return graph.network.add_select(condition, then_val, else_val).get_output(0)


def arange_dynamic(graph: Graph, length_1d_i64: trt.ITensor, max_len: int) -> trt.ITensor:
    """Return int32 [L] equal to 0..L-1 by slicing a prebuilt [max_len] constant."""
    table = constant(graph, np.arange(max_len, dtype=np.int32))
    layer = graph.network.add_slice(table, start=(0,), shape=(1,), stride=(1,))
    layer.set_input(2, length_1d_i64)
    return layer.get_output(0)


def slice_axis_static(
    graph: Graph,
    tensor: trt.ITensor,
    axis: int,
    start: int,
    size: int,
) -> trt.ITensor:
    """Slice a static range along ``axis`` while preserving dynamic extents on other axes."""
    rank = len(tensor.shape)
    full_shape = shape_of(graph, tensor)
    size_parts = []
    for dim in range(rank):
        if dim == axis:
            size_parts.append(constant(graph, np.array([size], dtype=np.int64)))
        else:
            size_parts.append(
                graph.network.add_slice(
                    full_shape, start=(dim,), shape=(1,), stride=(1,)
                ).get_output(0)
            )
    start_vec = tuple(start if dim == axis else 0 for dim in range(rank))
    layer = graph.network.add_slice(tensor, start=start_vec, shape=(1,) * rank, stride=(1,) * rank)
    layer.set_input(2, concat(graph, size_parts, axis=0))
    return layer.get_output(0)


def slice_prefix_dynamic(
    graph: Graph,
    tensor: trt.ITensor,
    axis: int,
    length_1d_i64: trt.ITensor,
) -> trt.ITensor:
    """Slice [0 : length] along ``axis`` on a tensor with otherwise static extents."""
    rank = len(tensor.shape)
    size_parts = []
    for dim in range(rank):
        if dim == axis:
            size_parts.append(length_1d_i64)
        else:
            size_parts.append(dimension(graph, tensor, dim))
    layer = graph.network.add_slice(
        tensor, start=(0,) * rank, shape=(1,) * rank, stride=(1,) * rank
    )
    layer.set_input(2, concat(graph, size_parts, axis=0))
    return layer.get_output(0)


def linear(
    graph: Graph,
    x: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    name: str | None = None,
) -> trt.ITensor:
    """Compute ``x @ weight.T (+ bias)`` in ``graph.compute`` dtype.

    ``name`` is the checkpoint name of the projection (without ``.weight``); an FP8 build
    quantizes the product when the quantization context has a scale for it.
    """
    rank = len(x.shape)
    if graph.quant is not None and graph.quant.should_quantize(name):
        out = graph.quant.matmul(graph.network, x, name, weight)
    else:
        w = constant_compute(graph, weight)
        if rank > 2:
            w = reshape(graph, w, (1,) * (rank - 2) + weight.shape)
        out = graph.network.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
    if bias is not None:
        b = constant_compute(graph, bias)
        b = reshape(graph, b, (1,) * (rank - 1) + (bias.shape[0],))
        out = elementwise(graph, trt.ElementWiseOperation.SUM, out, b)
    return out


def rms_norm(
    graph: Graph,
    x: trt.ITensor,
    weight: np.ndarray,
    eps: float,
) -> trt.ITensor:
    """CohereAsrV2RMSNorm: FP32 variance & rsqrt, then cast and multiply by weight."""
    rank = len(x.shape)
    x_fp32 = cast(graph, x, FP32)
    sq = elementwise(graph, trt.ElementWiseOperation.PROD, x_fp32, x_fp32)
    mean_sq = graph.network.add_reduce(
        sq, trt.ReduceOperation.AVG, 1 << (rank - 1), keep_dims=True
    ).get_output(0)
    denom = unary(
        graph,
        trt.UnaryOperation.SQRT,
        elementwise(graph, trt.ElementWiseOperation.SUM, mean_sq, scalar_fp32(graph, eps, rank)),
    )
    normed = cast(
        graph, elementwise(graph, trt.ElementWiseOperation.DIV, x_fp32, denom), graph.compute
    )
    w = reshape(graph, constant_compute(graph, weight), (1,) * (rank - 1) + (weight.shape[0],))
    return elementwise(graph, trt.ElementWiseOperation.PROD, normed, w)


def silu(graph: Graph, x: trt.ITensor) -> trt.ITensor:
    """SiLU in FP32, rounded once back to ``graph.compute``."""
    x_fp32 = cast(graph, x, FP32)
    sig = graph.network.add_activation(x_fp32, trt.ActivationType.SIGMOID).get_output(0)
    return cast(
        graph, elementwise(graph, trt.ElementWiseOperation.PROD, x_fp32, sig), graph.compute
    )


def swiglu_mlp(
    graph: Graph,
    x: trt.ITensor,
    gate_weight: np.ndarray,
    up_weight: np.ndarray,
    down_weight: np.ndarray,
    *,
    gate_bias: np.ndarray | None = None,
    up_bias: np.ndarray | None = None,
    down_bias: np.ndarray | None = None,
    prefix: str | None = None,
) -> trt.ITensor:
    def proj(stem: str) -> str | None:
        return f"{prefix}.{stem}" if prefix is not None else None

    gate = silu(graph, linear(graph, x, gate_weight, gate_bias, name=proj("gate_proj")))
    up = linear(graph, x, up_weight, up_bias, name=proj("up_proj"))
    return linear(
        graph,
        elementwise(graph, trt.ElementWiseOperation.PROD, gate, up),
        down_weight,
        down_bias,
        name=proj("down_proj"),
    )


def conv2d(
    graph: Graph,
    x: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    groups: int = 1,
) -> trt.ITensor:
    out_channels = weight.shape[0]
    kernel = (weight.shape[2], weight.shape[3])
    b_weights = compute_weights(graph, bias) if bias is not None else trt.Weights()
    layer = graph.network.add_convolution_nd(
        x, out_channels, kernel, compute_weights(graph, weight), b_weights
    )
    layer.stride_nd = stride
    layer.padding_nd = padding
    layer.num_groups = groups
    return layer.get_output(0)


def rope_tables(max_positions: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Precompute FP32 half-split RoPE cos/sin tables of shape [max_positions, head_dim]."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    positions = np.arange(max_positions, dtype=np.float64)[:, None]
    freqs = (positions * inv_freq[None, :]).astype(np.float32)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def apply_rope(
    graph: Graph,
    x: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    head_dim: int,
) -> trt.ITensor:
    """Apply half-split RoPE to ``x`` [B, H, T, D] with FP32 ``cos``/``sin`` [1, 1, T, D]."""
    half = head_dim // 2
    x_fp32 = cast(graph, x, FP32)
    x1 = slice_axis_static(graph, x_fp32, axis=3, start=0, size=half)
    x2 = slice_axis_static(graph, x_fp32, axis=3, start=half, size=half)
    neg_x2 = unary(graph, trt.UnaryOperation.NEG, x2)
    rotated = concat(graph, [neg_x2, x1], axis=3)
    term1 = elementwise(graph, trt.ElementWiseOperation.PROD, x_fp32, cos)
    term2 = elementwise(graph, trt.ElementWiseOperation.PROD, rotated, sin)
    return cast(
        graph, elementwise(graph, trt.ElementWiseOperation.SUM, term1, term2), graph.compute
    )


def repeat_kv(
    graph: Graph,
    x: trt.ITensor,
    num_kv_heads: int,
    num_groups: int,
    head_dim: int,
) -> trt.ITensor:
    """Expand [1, num_kv_heads, T, head_dim] to [1, num_kv_heads * num_groups, T, head_dim]."""
    if num_groups == 1:
        return x
    expanded = reshape(graph, x, (1, num_kv_heads, 1, -1, head_dim))
    tiled = concat(graph, [expanded] * num_groups, axis=2)
    return reshape(graph, tiled, (1, num_kv_heads * num_groups, -1, head_dim))


def scaled_dot_product_attention(
    graph: Graph,
    q: trt.ITensor,
    k: trt.ITensor,
    v: trt.ITensor,
    mask_fp32: trt.ITensor,
    head_dim: int,
) -> trt.ITensor:
    """FP32 attention scores & softmax, compute-dtype value projection: [1, H, Q, D]."""
    scale = 1.0 / math.sqrt(head_dim)
    scores = graph.network.add_matrix_multiply(
        cast(graph, q, FP32),
        trt.MatrixOperation.NONE,
        cast(graph, k, FP32),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    scores = elementwise(graph, trt.ElementWiseOperation.PROD, scores, scalar_fp32(graph, scale, 4))
    scores = elementwise(graph, trt.ElementWiseOperation.SUM, scores, mask_fp32)
    softmax = graph.network.add_softmax(scores)
    softmax.axes = 1 << 3
    probs = cast(graph, softmax.get_output(0), graph.compute)
    return graph.network.add_matrix_multiply(
        probs, trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
    ).get_output(0)
