# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly-typed FP32 TensorRT graph helpers for Mirage."""

from __future__ import annotations

import math

import numpy as np
try:
    import tensorrt as trt
except ModuleNotFoundError:
    trt = None  # type: ignore[assignment]

from .config import RMS_EPS


def make_walsh_matrix(dim: int = 512) -> np.ndarray:
    """Sequency-ordered orthonormal Walsh-Hadamard matrix of shape ``[dim, dim]`` in FP64."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    bits = int(round(math.log2(dim)))
    seq = []
    for j in range(dim):
        g = j ^ (j >> 1)
        rev = 0
        for b in range(bits):
            rev |= ((g >> b) & 1) << (bits - 1 - b)
        seq.append(rev)
    return h[seq, :] / math.sqrt(dim)


def band_matrix(weights: np.ndarray) -> np.ndarray:
    """Expand a ``[dim, 65]`` banded kernel into a dense ``[dim, dim]`` FP64 matrix."""
    dim, width = weights.shape
    half = width // 2
    dense = np.zeros((dim, dim), dtype=np.float64)
    for row in range(dim):
        c0 = max(0, row - half)
        c1 = min(dim - 1, row + half)
        dense[row, c0 : c1 + 1] = weights[row, (c0 - row + half) : (c1 - row + half + 1)]
    return dense


def add_constant(network, shape, values, dtype=np.float32):
    data = np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(shape))
    return network.add_constant(shape, data).get_output(0)


def add_scalar(network, rank: int, value: float, dtype=np.float32):
    return add_constant(network, (1,) * rank, np.full((1,), value, dtype=dtype), dtype=dtype)


def add_sum(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)


def add_sub(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.SUB).get_output(0)


def add_prod(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.PROD).get_output(0)


def add_div(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.DIV).get_output(0)


def add_sigmoid(network, tensor):
    return network.add_activation(tensor, trt.ActivationType.SIGMOID).get_output(0)


def add_silu(network, tensor):
    return add_prod(network, tensor, add_sigmoid(network, tensor))


def add_gelu_tanh(network, tensor):
    """Tanh-approximated GELU matching Mirage's HConvGLU."""
    rank = len(tensor.shape)
    x2 = add_prod(network, tensor, tensor)
    x3 = add_prod(network, x2, tensor)
    inner = add_sum(network, tensor, add_prod(network, x3, add_scalar(network, rank, 0.044715)))
    scaled = add_prod(network, inner, add_scalar(network, rank, math.sqrt(2.0 / math.pi)))
    th = network.add_activation(scaled, trt.ActivationType.TANH).get_output(0)
    gate = add_sum(network, add_scalar(network, rank, 1.0), th)
    return add_prod(network, add_prod(network, add_scalar(network, rank, 0.5), tensor), gate)


def add_softmax_last(network, scores):
    layer = network.add_softmax(scores)
    layer.axes = 1 << (len(scores.shape) - 1)
    return layer.get_output(0)


def add_rms_unit(network, tensor, axis: int = -1, eps: float = RMS_EPS):
    """Unit RMS normalization ``x / sqrt(mean(x^2) + eps)``."""
    rank = len(tensor.shape)
    norm_axis = axis if axis >= 0 else rank + axis
    sq = add_prod(network, tensor, tensor)
    mean_sq = network.add_reduce(sq, trt.ReduceOperation.AVG, 1 << norm_axis, True).get_output(0)
    denom = network.add_unary(
        add_sum(network, mean_sq, add_scalar(network, rank, eps)),
        trt.UnaryOperation.SQRT,
    ).get_output(0)
    return add_div(network, tensor, denom)


def add_zcrmsnorm(network, tensor, scale: np.ndarray, axis: int = -1, eps: float = RMS_EPS):
    """Zero-centered-scale RMSNorm ``(1 + scale) * x / sqrt(mean(x^2) + eps)``."""
    rank = len(tensor.shape)
    norm_axis = axis if axis >= 0 else rank + axis
    unit = add_rms_unit(network, tensor, axis=norm_axis, eps=eps)
    gamma = (1.0 + np.asarray(scale, dtype=np.float32)).reshape(
        *(int(tensor.shape[norm_axis]) if idx == norm_axis else 1 for idx in range(rank))
    )
    return add_prod(network, unit, add_constant(network, gamma.shape, gamma))


def add_linear(network, inp, weight: np.ndarray, bias: np.ndarray | None = None):
    """``inp @ weight^T (+ bias)`` for ``weight`` in ``[out, in]`` layout."""
    rank = len(inp.shape)
    w = np.asarray(weight, dtype=np.float32)
    shape = (1,) * (rank - 2) + tuple(w.shape)
    out = network.add_matrix_multiply(
        inp,
        trt.MatrixOperation.NONE,
        add_constant(network, shape, w),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    if bias is None:
        return out
    b_shape = (1,) * (rank - 1) + (int(w.shape[0]),)
    return add_sum(network, out, add_constant(network, b_shape, bias))


def add_conv2d(network, inp, weight_oihw: np.ndarray, *, stride: int = 1, pad: int = 1,
               groups: int = 1, bias: np.ndarray | None = None):
    w = np.ascontiguousarray(weight_oihw, dtype=np.float32)
    co, _, kh, kw = w.shape
    b = trt.Weights(np.ascontiguousarray(bias, dtype=np.float32)) if bias is not None else trt.Weights()
    conv = network.add_convolution_nd(inp, co, (kh, kw), trt.Weights(w), b)
    conv.stride_nd = (stride, stride)
    conv.padding_nd = (pad, pad)
    conv.num_groups = groups
    return conv.get_output(0)


def add_pointwise_nchw(network, inp, weight_oi: np.ndarray, bias: np.ndarray | None = None):
    w = np.ascontiguousarray(weight_oi, dtype=np.float32)[:, :, None, None]
    return add_conv2d(network, inp, w, stride=1, pad=0, groups=1, bias=bias)


def add_up2_nearest(network, inp):
    layer = network.add_resize(inp)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.scales = [1.0, 1.0, 2.0, 2.0]
    return layer.get_output(0)


def fold_hconv_glu_weights(
    gate_conv: np.ndarray,
    value_conv: np.ndarray,
    out_conv: np.ndarray,
    walsh_f64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold sequency Walsh transforms into dense HConvGLU linear weights."""
    mg = (band_matrix(gate_conv) @ walsh_f64).astype(np.float32)
    mv = (band_matrix(value_conv) @ walsh_f64).astype(np.float32)
    mo = (walsh_f64 @ band_matrix(out_conv)).astype(np.float32)
    return mg, mv, mo


def add_hconv_glu(network, inp, norm_scale: np.ndarray, gate_conv: np.ndarray,
                  gate_bias: np.ndarray, value_conv: np.ndarray, out_conv: np.ndarray,
                  walsh_f64: np.ndarray):
    """HConvGLU on ``[T, 512]`` with build-time Walsh-Hadamard band folding."""
    xn = add_zcrmsnorm(network, inp, norm_scale, axis=-1)
    mg, mv, mo = fold_hconv_glu_weights(gate_conv, value_conv, out_conv, walsh_f64)
    gate = add_gelu_tanh(network, add_linear(network, xn, mg, gate_bias))
    val = add_linear(network, xn, mv)
    return add_linear(network, add_prod(network, gate, val), mo)


def add_sinkhorn4x4(network, logits_4x4, iterations: int = 20):
    """Log-space Sinkhorn normalization over a ``[4, 4]`` matrix."""
    if iterations < 1:
        raise ValueError(f"sinkhorn iterations must be positive, got {iterations}")
    loop = network.add_loop()
    zero = network.add_constant((), np.array(0, dtype=np.int32)).get_output(0)
    one = network.add_constant((), np.array(1, dtype=np.int32)).get_output(0)
    limit = network.add_constant((), np.array(iterations, dtype=np.int32)).get_output(0)
    step = loop.add_recurrence(zero)
    cond = network.add_elementwise(
        step.get_output(0), limit, trt.ElementWiseOperation.LESS
    ).get_output(0)
    loop.add_trip_limit(cond, trt.TripLimit.WHILE)
    step.set_input(1, add_sum(network, step.get_output(0), one))
    rec = loop.add_recurrence(logits_4x4)
    x = rec.get_output(0)
    for axis in (1, 0):
        bit = 1 << axis
        mx = network.add_reduce(x, trt.ReduceOperation.MAX, bit, True).get_output(0)
        shifted = add_sub(network, x, mx)
        ex = network.add_unary(shifted, trt.UnaryOperation.EXP).get_output(0)
        sm = network.add_reduce(ex, trt.ReduceOperation.SUM, bit, True).get_output(0)
        lse = add_sum(network, mx, network.add_unary(sm, trt.UnaryOperation.LOG).get_output(0))
        x = add_sub(network, x, lse)
    rec.set_input(1, x)
    final_x = loop.add_loop_output(rec.get_output(0), trt.LoopOutput.LAST_VALUE).get_output(0)
    return network.add_unary(final_x, trt.UnaryOperation.EXP).get_output(0)
