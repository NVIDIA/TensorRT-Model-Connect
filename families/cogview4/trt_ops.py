# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned strongly typed TensorRT graph primitives for CogView4.

Activations (SiLU, SwiGLU, GELU), normalizations (scale-guarded RMSNorm,
LayerNorm, GroupNorm), AdaLN modulations, gated residuals, and rotary embeddings
run their intermediate arithmetic in FP32 to prevent BF16 overflow, underflow,
or cancellation, while linear layers, convolutions, and fused attention run in
the graph's compute dtype (BF16 or FP32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from .weights import to_bf16_checked

BF16 = trt.bfloat16
FP32 = trt.float32
DTYPES = {"bf16": BF16, "fp32": FP32}


@dataclass
class Graph:
    """One strongly typed TensorRT network plus host arrays anchored until build."""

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
    # Clear TF32 so FP32 paths retain full IEEE binary32 mantissa precision.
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


def _verify_serialized_plan(
    graph: Graph,
    plan: trt.IHostMemory,
    label: str,
    expected_max_out: dict[str, tuple[int, ...]] | None = None,
) -> None:
    """Deserialize ``plan`` and verify I/O names, dtypes, profile bounds, and kMax output shapes."""
    expected_in = {
        graph.network.get_input(i).name: (
            graph.network.get_input(i).dtype,
            tuple(int(d) for d in graph.network.get_input(i).shape),
        )
        for i in range(graph.network.num_inputs)
    }
    expected_out = {
        graph.network.get_output(i).name: (
            graph.network.get_output(i).dtype,
            tuple(int(d) for d in graph.network.get_output(i).shape),
        )
        for i in range(graph.network.num_outputs)
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError(f"TensorRT failed to deserialize built cogview4 {label} engine")

    actual_in: dict[str, tuple[trt.DataType, tuple[int, ...]]] = {}
    actual_out: dict[str, tuple[trt.DataType, tuple[int, ...]]] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        entry = (
            engine.get_tensor_dtype(name),
            tuple(int(d) for d in engine.get_tensor_shape(name)),
        )
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            actual_in[name] = entry
        else:
            actual_out[name] = entry
    if actual_in != expected_in or actual_out != expected_out:
        raise RuntimeError(f"cogview4 {label} serialized engine I/O signature mismatch")

    has_dynamic = any(any(d == -1 for d in shape) for _, shape in expected_in.values()) or any(
        any(d == -1 for d in shape) for _, shape in expected_out.values()
    )
    if not has_dynamic:
        for name, (_, exp_shape) in expected_out.items():
            if any(d <= 0 for d in exp_shape):
                raise RuntimeError(
                    f"cogview4 {label} invalid static output shape {exp_shape} for {name}"
                )
        return

    if hasattr(engine, "create_runtime_config"):
        rt_cfg = engine.create_runtime_config()
        rt_cfg.set_execution_context_allocation_strategy(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        ctx = engine.create_execution_context(rt_cfg)
    else:
        ctx = engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
    if ctx is None:
        raise RuntimeError(f"cogview4 {label} failed to create verification execution context")
    for name, (_, shape) in expected_in.items():
        if any(d == -1 for d in shape):
            if engine.num_optimization_profiles < 1:
                raise RuntimeError(f"cogview4 {label} dynamic input {name} lacks profile")
            lo, opt, hi = engine.get_tensor_profile_shape(name, 0)
            if any(a > b or b > c or a < 1 for a, b, c in zip(lo, opt, hi)):
                raise RuntimeError(f"cogview4 {label} invalid profile bounds for {name}")
            if not ctx.set_input_shape(name, tuple(int(d) for d in hi)):
                raise RuntimeError(f"cogview4 {label} failed to set kMax shape on {name}")
    if expected_max_out is not None and set(expected_max_out.keys()) != set(expected_out.keys()):
        raise RuntimeError(f"cogview4 {label} expected_max_out keys mismatch serialized outputs")
    for name, (_, exp_shape) in expected_out.items():
        resolved = tuple(int(d) for d in ctx.get_tensor_shape(name))
        if len(resolved) != len(exp_shape) or any(d <= 0 for d in resolved):
            raise RuntimeError(f"cogview4 {label} unresolved output shape {resolved} for {name}")
        if expected_max_out is not None and resolved != expected_max_out[name]:
            raise RuntimeError(
                f"cogview4 {label} output {name} kMax shape {resolved} != {expected_max_out[name]}"
            )
        for r_d, e_d in zip(resolved, exp_shape):
            if e_d != -1 and r_d != e_d:
                raise RuntimeError(
                    f"cogview4 {label} output {name} shape {resolved} != {exp_shape}"
                )


def serialize(
    graph: Graph,
    label: str,
    *,
    expected_max_out: dict[str, tuple[int, ...]] | None = None,
) -> trt.IHostMemory:
    plan = graph.builder.build_serialized_network(graph.network, graph.config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the cogview4 {label} engine")
    _verify_serialized_plan(graph, plan, label, expected_max_out=expected_max_out)
    return plan


def write_plan(
    graph: Graph,
    label: str,
    destination: BinaryIO,
    *,
    expected_max_out: dict[str, tuple[int, ...]] | None = None,
) -> None:
    plan = serialize(graph, label, expected_max_out=expected_max_out)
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
    return to_bf16_checked(values)


def compute_array(graph: Graph, values: np.ndarray) -> np.ndarray:
    if graph.compute == BF16:
        return bf16_array(values)
    out = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    if not np.all(np.isfinite(out)):
        raise ValueError("cogview4 weight or constant contains NaN or Inf in FP32")
    return out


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


def maximum(graph: Graph, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
    return _ew(graph, left, right, trt.ElementWiseOperation.MAX)


def add_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return add(graph, tensor, scalar(graph, value, tensor))


def mul_scalar(graph: Graph, tensor: trt.ITensor, value: float) -> trt.ITensor:
    return mul(graph, tensor, scalar(graph, value, tensor))


def residual_add(graph: Graph, residual: trt.ITensor, delta: trt.ITensor) -> trt.ITensor:
    """Accumulate residual sum in FP32 and cast back to ``residual.dtype``."""
    return cast(
        graph, add(graph, cast(graph, residual, FP32), cast(graph, delta, FP32)), residual.dtype
    )


def gated_residual_add(
    graph: Graph, residual: trt.ITensor, sublayer: trt.ITensor, gate: trt.ITensor
) -> trt.ITensor:
    """Compute ``residual + sublayer * gate`` in FP32 to preserve small AdaLN gates."""
    prod = mul(graph, cast(graph, sublayer, FP32), cast(graph, gate, FP32))
    return cast(graph, add(graph, cast(graph, residual, FP32), prod), residual.dtype)


def silu(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """SiLU computed in FP32 and cast back to ``tensor.dtype``."""
    wide = cast(graph, tensor, FP32)
    sig = graph.network.add_activation(wide, trt.ActivationType.SIGMOID).get_output(0)
    return cast(graph, mul(graph, wide, sig), tensor.dtype)


def swiglu_fp32(graph: Graph, gate: trt.ITensor, up: trt.ITensor) -> trt.ITensor:
    """``up * silu(gate)`` retained in FP32 for an FP32 down-projection."""
    gate_wide = cast(graph, gate, FP32)
    up_wide = cast(graph, up, FP32)
    sig = graph.network.add_activation(gate_wide, trt.ActivationType.SIGMOID).get_output(0)
    return mul(graph, up_wide, mul(graph, gate_wide, sig))


def swiglu(graph: Graph, gate: trt.ITensor, up: trt.ITensor) -> trt.ITensor:
    """``up * silu(gate)`` computed in FP32 before casting to ``gate.dtype``."""
    return cast(graph, swiglu_fp32(graph, gate, up), gate.dtype)


def gelu_tanh(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """Tanh-approximated GELU (``gelu-approximate``) computed in FP32."""
    wide = cast(graph, tensor, FP32)
    cube = mul(graph, mul(graph, wide, wide), wide)
    inner = add(graph, wide, mul_scalar(graph, cube, 0.044715))
    scaled = mul_scalar(graph, inner, math.sqrt(2.0 / math.pi))
    tanh_val = graph.network.add_activation(scaled, trt.ActivationType.TANH).get_output(0)
    gate = add_scalar(graph, tanh_val, 1.0)
    out = mul(graph, mul_scalar(graph, wide, 0.5), gate)
    return cast(graph, out, tensor.dtype)


def prepare_linear_constants(
    graph: Graph,
    rank: int,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> tuple[trt.ITensor, trt.ITensor | None]:
    """Create reusable weight/bias constant tensors once for multi-stream linear layers."""
    out_features, in_features = weight.shape
    lead = (1,) * (rank - 2)
    w_t = np.ascontiguousarray(compute_array(graph, weight).T).reshape(
        *lead, in_features, out_features
    )
    rhs = constant_compute(graph, w_t)
    bias_t = (
        constant_compute(graph, np.asarray(bias).reshape(*lead, 1, out_features))
        if bias is not None
        else None
    )
    return rhs, bias_t


def linear_prepared(
    graph: Graph,
    tensor: trt.ITensor,
    rhs: trt.ITensor,
    bias_t: trt.ITensor | None = None,
) -> trt.ITensor:
    in_features = int(rhs.shape[-2])
    if int(tensor.shape[-1]) != in_features:
        raise ValueError(f"linear expects {in_features} input features, got {tensor.shape[-1]}")
    prod = graph.network.add_matrix_multiply(
        cast(graph, tensor, graph.compute),
        trt.MatrixOperation.NONE,
        rhs,
        trt.MatrixOperation.NONE,
    ).get_output(0)
    if bias_t is not None:
        prod = add(graph, prod, bias_t)
    return prod


def linear_fp32(
    graph: Graph,
    tensor_fp32: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> trt.ITensor:
    """FP32 ``tensor_fp32 @ weight.T (+ bias)`` cast back to ``graph.compute``."""
    out_features, in_features = weight.shape
    rank = len(tensor_fp32.shape)
    if int(tensor_fp32.shape[-1]) != in_features:
        raise ValueError(
            f"linear_fp32 expects {in_features} input features, got {tensor_fp32.shape[-1]}"
        )
    lead = (1,) * (rank - 2)
    w_f32 = np.ascontiguousarray(np.asarray(weight, dtype=np.float32).T).reshape(
        *lead, in_features, out_features
    )
    if not np.all(np.isfinite(w_f32)):
        raise ValueError("cogview4 weight contains NaN or Inf in FP32")
    rhs = constant(graph, w_f32)
    prod = graph.network.add_matrix_multiply(
        cast(graph, tensor_fp32, FP32),
        trt.MatrixOperation.NONE,
        rhs,
        trt.MatrixOperation.NONE,
    ).get_output(0)
    if bias is not None:
        b_f32 = np.ascontiguousarray(np.asarray(bias, dtype=np.float32)).reshape(
            *lead, 1, out_features
        )
        if not np.all(np.isfinite(b_f32)):
            raise ValueError("cogview4 bias contains NaN or Inf in FP32")
        prod = add(graph, prod, constant(graph, b_f32))
    return cast(graph, prod, graph.compute)


def linear(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> trt.ITensor:
    """``tensor @ weight.T (+ bias)`` for checkpoint weight ``[out, in]``."""
    rhs, bias_t = prepare_linear_constants(graph, len(tensor.shape), weight, bias)
    return linear_prepared(graph, tensor, rhs, bias_t)


def _unit_scale(graph: Graph, wide_fp32: trt.ITensor, axis_mask: int) -> trt.ITensor:
    """``max(reduce_max(abs(wide_fp32)), 1.0)``: exact 1.0 when ``|x| <= 1``, prevents ``x^2`` overflow."""
    abs_val = graph.network.add_unary(wide_fp32, trt.UnaryOperation.ABS).get_output(0)
    max_val = graph.network.add_reduce(
        abs_val, trt.ReduceOperation.MAX, axis_mask, True
    ).get_output(0)
    return maximum(graph, max_val, scalar(graph, 1.0, max_val))


# Smallest normal FP32 value: guards zero-variance centered LayerNorm / GroupNorm against 0/0 = NaN
# when scale >= 1e20 overflows scale*scale to +inf, without raising any configured eps >= FLT_MIN.
_FLT32_TINY = float(np.finfo(np.float32).tiny)


def _scaled_centered_eps(graph: Graph, eps: float, scale: trt.ITensor) -> trt.ITensor:
    raw = div(graph, scalar(graph, eps, scale), mul(graph, scale, scale))
    floor_val = min(float(eps), _FLT32_TINY)
    return maximum(graph, raw, scalar(graph, floor_val, scale))


def rms_norm(graph: Graph, tensor: trt.ITensor, weight: np.ndarray, eps: float) -> trt.ITensor:
    """Scale-guarded FP32 RMSNorm matching ``GlmRMSNorm`` (cast before weight).

    When ``max(|x|) <= 1``, ``scale == 1`` and ``eps / scale^2 == eps`` exactly (preserving
    arbitrarily small configured epsilons). When ``max(|x|) > 1``, ``max(|u|) == 1`` so
    ``mean(u^2) >= 1/D > 0`` even if ``scale^2`` overflows to ``+inf``.
    """
    rank = len(tensor.shape)
    axis_mask = 1 << (rank - 1)
    wide = cast(graph, tensor, FP32)
    scale = _unit_scale(graph, wide, axis_mask)
    u = div(graph, wide, scale)
    eps_t = div(graph, scalar(graph, eps, scale), mul(graph, scale, scale))
    mean_u2 = graph.network.add_reduce(
        mul(graph, u, u), trt.ReduceOperation.AVG, axis_mask, True
    ).get_output(0)
    denom = graph.network.add_unary(add(graph, mean_u2, eps_t), trt.UnaryOperation.SQRT).get_output(
        0
    )
    normed = cast(graph, div(graph, u, denom), tensor.dtype)
    shape = (1,) * (rank - 1) + (weight.shape[0],)
    w = (
        constant_compute(graph, np.asarray(weight).reshape(shape))
        if tensor.dtype == graph.compute
        else constant(graph, np.asarray(weight, dtype=np.float32).reshape(shape))
    )
    return mul(graph, normed, w)


def layer_norm_no_affine_fp32(graph: Graph, tensor: trt.ITensor, eps: float) -> trt.ITensor:
    """Scale-guarded LayerNorm over the last axis without affine parameters, returning FP32."""
    rank = len(tensor.shape)
    axis_mask = 1 << (rank - 1)
    wide = cast(graph, tensor, FP32)
    scale = _unit_scale(graph, wide, axis_mask)
    u = div(graph, wide, scale)
    mean_u = graph.network.add_reduce(u, trt.ReduceOperation.AVG, axis_mask, True).get_output(0)
    centered_u = sub(graph, u, mean_u)
    var_u = graph.network.add_reduce(
        mul(graph, centered_u, centered_u), trt.ReduceOperation.AVG, axis_mask, True
    ).get_output(0)
    eps_t = _scaled_centered_eps(graph, eps, scale)
    denom = graph.network.add_unary(add(graph, var_u, eps_t), trt.UnaryOperation.SQRT).get_output(0)
    return div(graph, centered_u, denom)


def layer_norm_no_affine(graph: Graph, tensor: trt.ITensor, eps: float) -> trt.ITensor:
    """Scale-guarded LayerNorm over the last axis cast back to ``tensor.dtype``."""
    return cast(graph, layer_norm_no_affine_fp32(graph, tensor, eps), tensor.dtype)


def group_norm(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    num_groups: int,
    eps: float = 1e-6,
) -> trt.ITensor:
    """Scale-guarded GroupNorm for static ``[1, C, H, W]`` computed in FP32."""
    batch, channels, height, width = shape_of(tensor)
    if channels % num_groups != 0:
        raise ValueError(f"channels={channels} not divisible by num_groups={num_groups}")
    per_group = channels // num_groups
    wide = cast(graph, tensor, FP32)
    grouped = reshape(graph, wide, (batch, num_groups, per_group * height * width))
    axis_mask = 1 << 2
    scale = _unit_scale(graph, grouped, axis_mask)
    u = div(graph, grouped, scale)
    mean_u = graph.network.add_reduce(u, trt.ReduceOperation.AVG, axis_mask, True).get_output(0)
    centered_u = sub(graph, u, mean_u)
    var_u = graph.network.add_reduce(
        mul(graph, centered_u, centered_u), trt.ReduceOperation.AVG, axis_mask, True
    ).get_output(0)
    eps_t = _scaled_centered_eps(graph, eps, scale)
    denom = graph.network.add_unary(add(graph, var_u, eps_t), trt.UnaryOperation.SQRT).get_output(0)
    normed = reshape(graph, div(graph, centered_u, denom), (batch, channels, height, width))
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
) -> trt.ITensor:
    """Scaled dot-product attention on ``[1, heads, S, D]`` with symmetric ``D^-0.25`` pre-scaling."""
    head_dim = int(query.shape[-1])
    q_factor = head_dim**-0.25
    scaled_q = cast(graph, mul_scalar(graph, cast(graph, query, FP32), q_factor), query.dtype)
    scaled_k = cast(graph, mul_scalar(graph, cast(graph, key, FP32), q_factor), key.dtype)
    layer = graph.network.add_attention(
        scaled_q, scaled_k, value, trt.AttentionNormalizationOp.SOFTMAX, causal
    )
    if layer is None:
        raise RuntimeError("TensorRT refused add_attention")
    layer.decomposable = True
    return layer.get_output(0)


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
