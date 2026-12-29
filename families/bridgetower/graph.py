# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly-typed TensorRT graphs for BridgeTower (vision, text, and cross-modal engines)."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import BridgeTowerConfig
from .weights import LoadedWeights

_PRECISIONS = {"fp16": trt.DataType.HALF, "fp32": trt.DataType.FLOAT}
_MASK_NEG_INF = -1.0e9
_MASK_NEG_FP16 = float(np.finfo(np.float16).min)
_QUICK_GELU_ALPHA = 1.702
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def _np_dtype(dtype: trt.DataType) -> np.dtype:
    if dtype == trt.DataType.FLOAT:
        return np.dtype(np.float32)
    if dtype == trt.DataType.HALF:
        return np.dtype(np.float16)
    if dtype == trt.DataType.INT32:
        return np.dtype(np.int32)
    if dtype == trt.DataType.INT64:
        return np.dtype(np.int64)
    raise ValueError(f"Unsupported TRT dtype: {dtype}")


def _const(
    network: trt.INetworkDefinition,
    array: np.ndarray,
    dtype: trt.DataType,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    if dtype == trt.DataType.HALF:
        f32 = np.asarray(array, dtype=np.float32)
        fp16_max = float(np.finfo(np.float16).max)
        if not np.all(np.isfinite(f32)) or (f32.size > 0 and float(np.max(np.abs(f32))) > fp16_max):
            raise ValueError(
                f"bridgetower FP16 constant {name!r} exceeds float16 finite range ({fp16_max})"
            )
    arr = np.asarray(array, dtype=_np_dtype(dtype))
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    keepalive.append(arr)
    layer = network.add_constant(arr.shape, trt.Weights(arr))
    layer.name = name
    return layer.get_output(0)


def _cast(
    network: trt.INetworkDefinition, tensor: trt.ITensor, dtype: trt.DataType, name: str
) -> trt.ITensor:
    if tensor.dtype == dtype:
        return tensor
    layer = network.add_cast(tensor, dtype)
    layer.name = name
    return layer.get_output(0)


def _linear(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray | None,
    compute_dtype: trt.DataType,
    keepalive: list[np.ndarray],
    name: str,
    quant=None,
    qname: str | None = None,
) -> trt.ITensor:
    x_in = _cast(network, x, compute_dtype, f"{name}.in_cast")
    rank = len(x_in.shape)
    fp8_matmul = quant.matmul(qname) if quant is not None and qname is not None else None
    if fp8_matmul is not None:
        # FP8 projection: static-scale Q/DQ on the input, FP8 weight, GEMM in compute_dtype.
        out = fp8_matmul(network, x_in)
    else:
        # weight is stored as [out_features, in_features]; broadcast leading batch dims.
        w_shape = (1,) * (rank - 2) + weight.shape
        w_const = _const(network, weight.reshape(w_shape), compute_dtype, keepalive, f"{name}.w")
        mm = network.add_matrix_multiply(
            x_in,
            trt.MatrixOperation.NONE,
            w_const,
            trt.MatrixOperation.TRANSPOSE,
        )
        mm.name = f"{name}.mm"
        out = mm.get_output(0)
    if bias is not None:
        b_shape = (1,) * (rank - 1) + bias.shape
        b_const = _const(network, bias.reshape(b_shape), compute_dtype, keepalive, f"{name}.b")
        add = network.add_elementwise(out, b_const, trt.ElementWiseOperation.SUM)
        add.name = f"{name}.add_bias"
        out = add.get_output(0)
    return out


def _layernorm_fp32(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float,
    keepalive: list[np.ndarray],
    name: str,
    compute_dtype: trt.DataType = trt.DataType.FLOAT,
) -> trt.ITensor:
    if compute_dtype != trt.DataType.FLOAT:
        return _layernorm_stats_fp32(network, x, weight, bias, eps, keepalive, name)
    # Scale each row by an exact power of two
    #   s = 2^clamp(floor(log2(max(max_abs(x), sqrt(eps)))), -126, 127)
    # BEFORE computing mean, centered differences, and variance. Flooring at sqrt(eps) keeps
    # (eps / s) / s <= 4 (no overflow), scaling down prevents large-input overflow, scaling up
    # prevents subnormal variance underflow on tiny inputs, and power-of-two scaling plus
    # min-shifting eliminates mantissa cancellation on near-constant and constant rows.
    x32 = _cast(network, x, trt.DataType.FLOAT, f"{name}.to_fp32")
    rank = len(x32.shape)
    last_axis_mask = 1 << (rank - 1)
    abs_x = network.add_unary(x32, trt.UnaryOperation.ABS)
    abs_x.name = f"{name}.abs_x"
    max_abs = network.add_reduce(abs_x.get_output(0), trt.ReduceOperation.MAX, last_axis_mask, keep_dims=True)
    max_abs.name = f"{name}.max_abs"
    scale_floor = max(math.sqrt(float(np.float32(eps))), float(np.ldexp(1.0, -126)))
    floor_const = _const(
        network,
        np.full((1,) * rank, scale_floor, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.scale_floor",
    )
    clamped_max = network.add_elementwise(max_abs.get_output(0), floor_const, trt.ElementWiseOperation.MAX)
    clamped_max.name = f"{name}.clamped_max"
    ln_max = network.add_unary(clamped_max.get_output(0), trt.UnaryOperation.LOG)
    ln_max.name = f"{name}.ln_max"
    inv_ln2 = _const(
        network,
        np.full((1,) * rank, 1.0 / math.log(2.0), dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.inv_ln2",
    )
    log2_est = network.add_elementwise(ln_max.get_output(0), inv_ln2, trt.ElementWiseOperation.PROD)
    log2_est.name = f"{name}.log2_est"
    exp_floor = network.add_unary(log2_est.get_output(0), trt.UnaryOperation.FLOOR)
    exp_floor.name = f"{name}.exp_floor"
    min_exp_const = _const(
        network,
        np.full((1,) * rank, -126.0, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.min_exp",
    )
    max_exp_const = _const(
        network,
        np.full((1,) * rank, 127.0, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.max_exp",
    )
    exp_ge_min = network.add_elementwise(exp_floor.get_output(0), min_exp_const, trt.ElementWiseOperation.MAX)
    exp_ge_min.name = f"{name}.exp_ge_min"
    exp_clamped = network.add_elementwise(exp_ge_min.get_output(0), max_exp_const, trt.ElementWiseOperation.MIN)
    exp_clamped.name = f"{name}.exp_clamped"
    two_const = _const(
        network,
        np.full((1,) * rank, 2.0, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.two",
    )
    row_scale = network.add_elementwise(two_const, exp_clamped.get_output(0), trt.ElementWiseOperation.POW)
    row_scale.name = f"{name}.row_scale"
    x_scaled = network.add_elementwise(x32, row_scale.get_output(0), trt.ElementWiseOperation.DIV)
    x_scaled.name = f"{name}.x_scaled"
    # Shift by row minimum only on same-sign rows (min * max > 0) so constant and near-constant
    # rows avoid cancellation while mixed-sign rows preserve small values near zero.
    min_x = network.add_reduce(x_scaled.get_output(0), trt.ReduceOperation.MIN, last_axis_mask, keep_dims=True)
    min_x.name = f"{name}.min_x"
    max_x = network.add_reduce(x_scaled.get_output(0), trt.ReduceOperation.MAX, last_axis_mask, keep_dims=True)
    max_x.name = f"{name}.max_x"
    sign_prod = network.add_elementwise(min_x.get_output(0), max_x.get_output(0), trt.ElementWiseOperation.PROD)
    sign_prod.name = f"{name}.sign_prod"
    zero_const = _const(
        network,
        np.zeros((1,) * rank, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.zero",
    )
    same_sign = network.add_elementwise(sign_prod.get_output(0), zero_const, trt.ElementWiseOperation.GREATER)
    same_sign.name = f"{name}.same_sign"
    shift = network.add_select(same_sign.get_output(0), min_x.get_output(0), zero_const)
    shift.name = f"{name}.shift_val"
    u = network.add_elementwise(x_scaled.get_output(0), shift.get_output(0), trt.ElementWiseOperation.SUB)
    u.name = f"{name}.shift_min"
    mean = network.add_reduce(u.get_output(0), trt.ReduceOperation.AVG, last_axis_mask, keep_dims=True)
    mean.name = f"{name}.mean"
    diff = network.add_elementwise(u.get_output(0), mean.get_output(0), trt.ElementWiseOperation.SUB)
    diff.name = f"{name}.diff"
    sq = network.add_elementwise(diff.get_output(0), diff.get_output(0), trt.ElementWiseOperation.PROD)
    sq.name = f"{name}.sq"
    var = network.add_reduce(sq.get_output(0), trt.ReduceOperation.AVG, last_axis_mask, keep_dims=True)
    var.name = f"{name}.var"
    eps_const = _const(
        network,
        np.full((1,) * rank, eps, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.eps",
    )
    eps_over_s = network.add_elementwise(eps_const, row_scale.get_output(0), trt.ElementWiseOperation.DIV)
    eps_over_s.name = f"{name}.eps_over_scale"
    scaled_eps = network.add_elementwise(
        eps_over_s.get_output(0), row_scale.get_output(0), trt.ElementWiseOperation.DIV
    )
    scaled_eps.name = f"{name}.scaled_eps"
    var_eps = network.add_elementwise(var.get_output(0), scaled_eps.get_output(0), trt.ElementWiseOperation.SUM)
    var_eps.name = f"{name}.var_eps"
    std_raw = network.add_unary(var_eps.get_output(0), trt.UnaryOperation.SQRT)
    std_raw.name = f"{name}.std_raw"
    tiny_const = _const(
        network,
        np.full((1,) * rank, 1.0e-30, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.std_floor",
    )
    std = network.add_elementwise(std_raw.get_output(0), tiny_const, trt.ElementWiseOperation.MAX)
    std.name = f"{name}.std"
    normed = network.add_elementwise(diff.get_output(0), std.get_output(0), trt.ElementWiseOperation.DIV)
    normed.name = f"{name}.div"
    param_shape = (1,) * (rank - 1) + weight.shape
    w_const = _const(network, weight.reshape(param_shape), trt.DataType.FLOAT, keepalive, f"{name}.w")
    b_const = _const(network, bias.reshape(param_shape), trt.DataType.FLOAT, keepalive, f"{name}.b")
    scaled = network.add_elementwise(normed.get_output(0), w_const, trt.ElementWiseOperation.PROD)
    scaled.name = f"{name}.scale"
    shifted = network.add_elementwise(scaled.get_output(0), b_const, trt.ElementWiseOperation.SUM)
    shifted.name = f"{name}.shift"
    return shifted.get_output(0)


def _layernorm_stats_fp32(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    # Reduced-precision builds: one TensorRT normalization layer that takes its statistics in
    # FP32 and returns FP32 rows (the residual stream stays FP32).
    x32 = _cast(network, x, trt.DataType.FLOAT, f"{name}.to_fp32")
    rank = len(x32.shape)
    param_shape = (1,) * (rank - 1) + weight.shape
    w_const = _const(network, weight.reshape(param_shape), trt.DataType.FLOAT, keepalive, f"{name}.w")
    b_const = _const(network, bias.reshape(param_shape), trt.DataType.FLOAT, keepalive, f"{name}.b")
    norm = network.add_normalization(x32, w_const, b_const, 1 << (rank - 1))
    norm.epsilon = float(eps)
    norm.name = f"{name}.norm"
    return norm.get_output(0)


def _quick_gelu_fp32(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    x32 = _cast(network, x, trt.DataType.FLOAT, f"{name}.to_fp32")
    alpha = _const(
        network,
        np.full((1,) * len(x32.shape), _QUICK_GELU_ALPHA, dtype=np.float32),
        trt.DataType.FLOAT,
        keepalive,
        f"{name}.alpha",
    )
    scaled = network.add_elementwise(x32, alpha, trt.ElementWiseOperation.PROD)
    scaled.name = f"{name}.mul_alpha"
    sig = network.add_activation(scaled.get_output(0), trt.ActivationType.SIGMOID)
    sig.name = f"{name}.sigmoid"
    out = network.add_elementwise(x32, sig.get_output(0), trt.ElementWiseOperation.PROD)
    out.name = f"{name}.mul"
    return out.get_output(0)


def _gelu_erf_fp32(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    x32 = _cast(network, x, trt.DataType.FLOAT, f"{name}.to_fp32")
    ones_shape = (1,) * len(x32.shape)
    inv_sqrt2 = _const(
        network, np.full(ones_shape, _INV_SQRT_2, dtype=np.float32), trt.DataType.FLOAT, keepalive, f"{name}.inv_sqrt2"
    )
    one = _const(
        network, np.full(ones_shape, 1.0, dtype=np.float32), trt.DataType.FLOAT, keepalive, f"{name}.one"
    )
    half = _const(
        network, np.full(ones_shape, 0.5, dtype=np.float32), trt.DataType.FLOAT, keepalive, f"{name}.half"
    )
    scaled = network.add_elementwise(x32, inv_sqrt2, trt.ElementWiseOperation.PROD)
    scaled.name = f"{name}.scale"
    erf = network.add_unary(scaled.get_output(0), trt.UnaryOperation.ERF)
    erf.name = f"{name}.erf"
    one_plus = network.add_elementwise(erf.get_output(0), one, trt.ElementWiseOperation.SUM)
    one_plus.name = f"{name}.one_plus"
    half_x = network.add_elementwise(x32, half, trt.ElementWiseOperation.PROD)
    half_x.name = f"{name}.half_x"
    out = network.add_elementwise(half_x.get_output(0), one_plus.get_output(0), trt.ElementWiseOperation.PROD)
    out.name = f"{name}.out"
    return out.get_output(0)


def _dynamic_seq_len_1d(
    network: trt.INetworkDefinition, x_3d: trt.ITensor, name: str
) -> trt.ITensor:
    shape_layer = network.add_shape(x_3d)
    shape_layer.name = f"{name}.shape"
    sl = network.add_slice(shape_layer.get_output(0), (1,), (1,), (1,))
    sl.name = f"{name}.seq_len"
    return sl.get_output(0)


def _reshape_bshd_to_bhsd(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    num_heads: int,
    head_dim: int,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    sh = network.add_shuffle(x)
    sh.name = f"{name}.split_heads"
    if x.shape[1] >= 0:
        sh.reshape_dims = (1, x.shape[1], num_heads, head_dim)
    else:
        seq_len = _dynamic_seq_len_1d(network, x, f"{name}.dyn")
        c_one = _const(network, np.array([1], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.c1")
        c_hd = _const(
            network, np.array([num_heads, head_dim], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.chd"
        )
        cat = network.add_concatenation([c_one, seq_len, c_hd])
        cat.axis = 0
        cat.name = f"{name}.shape4"
        sh.set_input(1, cat.get_output(0))
    sh.second_transpose = (0, 2, 1, 3)
    return sh.get_output(0)


def _reshape_bhsd_to_bsd(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    q_ref_3d: trt.ITensor,
    hidden_size: int,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    sh = network.add_shuffle(x)
    sh.name = f"{name}.merge_heads"
    sh.first_transpose = (0, 2, 1, 3)
    if q_ref_3d.shape[1] >= 0:
        sh.reshape_dims = (1, q_ref_3d.shape[1], hidden_size)
    else:
        seq_len = _dynamic_seq_len_1d(network, q_ref_3d, f"{name}.dyn")
        c_one = _const(network, np.array([1], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.c1")
        c_d = _const(network, np.array([hidden_size], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.cd")
        cat = network.add_concatenation([c_one, seq_len, c_d])
        cat.axis = 0
        cat.name = f"{name}.shape3"
        sh.set_input(1, cat.get_output(0))
    return sh.get_output(0)


def _attention_fp32(
    network: trt.INetworkDefinition,
    q_bhsd: trt.ITensor,
    k_bhsd: trt.ITensor,
    v_bhsd: trt.ITensor,
    head_dim: int,
    key_mask_bool_4d: trt.ITensor | None,
    keepalive: list[np.ndarray],
    name: str,
    compute_dtype: trt.DataType = trt.DataType.FLOAT,
) -> trt.ITensor:
    # FP32 builds scale Q in FP32 before Q @ K^T and run softmax + weighted value sum in FP32.
    # FP16 builds run the same graph in FP16 so TensorRT can fuse it into one attention kernel.
    dtype = compute_dtype
    q32 = _cast(network, q_bhsd, dtype, f"{name}.q_fp32")
    k32 = _cast(network, k_bhsd, dtype, f"{name}.k_fp32")
    v32 = _cast(network, v_bhsd, dtype, f"{name}.v_fp32")
    scale = _const(
        network,
        np.full((1, 1, 1, 1), head_dim**-0.5, dtype=np.float32),
        dtype,
        keepalive,
        f"{name}.scale",
    )
    q_scaled = network.add_elementwise(q32, scale, trt.ElementWiseOperation.PROD)
    q_scaled.name = f"{name}.q_scaled"
    scores = network.add_matrix_multiply(
        q_scaled.get_output(0),
        trt.MatrixOperation.NONE,
        k32,
        trt.MatrixOperation.TRANSPOSE,
    )
    scores.name = f"{name}.qk"
    score_tensor = scores.get_output(0)
    if key_mask_bool_4d is not None:
        mask_value = _MASK_NEG_INF if dtype == trt.DataType.FLOAT else _MASK_NEG_FP16
        neg_inf = _const(
            network,
            np.full((1, 1, 1, 1), mask_value, dtype=np.float32),
            dtype,
            keepalive,
            f"{name}.neg_inf",
        )
        sel = network.add_select(key_mask_bool_4d, score_tensor, neg_inf)
        sel.name = f"{name}.mask_select"
        score_tensor = sel.get_output(0)
    sm = network.add_softmax(score_tensor)
    sm.axes = 1 << 3
    sm.name = f"{name}.softmax"
    ctx = network.add_matrix_multiply(
        sm.get_output(0),
        trt.MatrixOperation.NONE,
        v32,
        trt.MatrixOperation.NONE,
    )
    ctx.name = f"{name}.pv"
    return ctx.get_output(0)


def _make_key_mask_bool_4d(
    network: trt.INetworkDefinition,
    attention_mask_2d: trt.ITensor,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    zero = _const(network, np.zeros((1, 1), dtype=np.int32), trt.DataType.INT32, keepalive, f"{name}.zero")
    cmp_layer = network.add_elementwise(attention_mask_2d, zero, trt.ElementWiseOperation.GREATER)
    cmp_layer.name = f"{name}.gt0"
    sh = network.add_shuffle(cmp_layer.get_output(0))
    sh.name = f"{name}.unsqueeze4"
    shape_layer = network.add_shape(attention_mask_2d)
    shape_layer.name = f"{name}.mshape"
    seq_len = network.add_slice(shape_layer.get_output(0), (1,), (1,), (1,))
    seq_len.name = f"{name}.mlen"
    ones3 = _const(network, np.array([1, 1, 1], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.ones3")
    cat = network.add_concatenation([ones3, seq_len.get_output(0)])
    cat.axis = 0
    cat.name = f"{name}.shape4"
    sh.set_input(1, cat.get_output(0))
    return sh.get_output(0)


def _bert_attention_block(
    network: trt.INetworkDefinition,
    query_states: trt.ITensor,
    kv_states: trt.ITensor,
    tensors: dict[str, np.ndarray],
    prefix: str,
    num_heads: int,
    hidden_size: int,
    eps: float,
    key_mask_bool_4d: trt.ITensor | None,
    compute_dtype: trt.DataType,
    keepalive: list[np.ndarray],
    quant=None,
) -> trt.ITensor:
    head_dim = hidden_size // num_heads
    q = _linear(
        network,
        query_states,
        tensors[f"{prefix}.self.query.weight"],
        tensors[f"{prefix}.self.query.bias"],
        compute_dtype,
        keepalive,
        f"{prefix}.q",
        quant,
        f"{prefix}.self.query",
    )
    k = _linear(
        network,
        kv_states,
        tensors[f"{prefix}.self.key.weight"],
        tensors[f"{prefix}.self.key.bias"],
        compute_dtype,
        keepalive,
        f"{prefix}.k",
        quant,
        f"{prefix}.self.key",
    )
    v = _linear(
        network,
        kv_states,
        tensors[f"{prefix}.self.value.weight"],
        tensors[f"{prefix}.self.value.bias"],
        compute_dtype,
        keepalive,
        f"{prefix}.v",
        quant,
        f"{prefix}.self.value",
    )
    q_h = _reshape_bshd_to_bhsd(network, q, num_heads, head_dim, keepalive, f"{prefix}.q")
    k_h = _reshape_bshd_to_bhsd(network, k, num_heads, head_dim, keepalive, f"{prefix}.k")
    v_h = _reshape_bshd_to_bhsd(network, v, num_heads, head_dim, keepalive, f"{prefix}.v")
    ctx_h = _attention_fp32(
        network, q_h, k_h, v_h, head_dim, key_mask_bool_4d, keepalive, f"{prefix}.attn", compute_dtype
    )
    ctx = _reshape_bhsd_to_bsd(network, ctx_h, query_states, hidden_size, keepalive, f"{prefix}.ctx")
    proj = _linear(
        network,
        ctx,
        tensors[f"{prefix}.output.dense.weight"],
        tensors[f"{prefix}.output.dense.bias"],
        compute_dtype,
        keepalive,
        f"{prefix}.out_proj",
        quant,
        f"{prefix}.output.dense",
    )
    proj32 = _cast(network, proj, trt.DataType.FLOAT, f"{prefix}.out_fp32")
    res_in32 = _cast(network, query_states, trt.DataType.FLOAT, f"{prefix}.res_fp32")
    added = network.add_elementwise(proj32, res_in32, trt.ElementWiseOperation.SUM)
    added.name = f"{prefix}.res_add"
    return _layernorm_fp32(
        network,
        added.get_output(0),
        tensors[f"{prefix}.output.LayerNorm.weight"],
        tensors[f"{prefix}.output.LayerNorm.bias"],
        eps,
        keepalive,
        f"{prefix}.ln",
        compute_dtype,
    )


def _bert_ffn_block(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    tensors: dict[str, np.ndarray],
    prefix: str,
    eps: float,
    compute_dtype: trt.DataType,
    keepalive: list[np.ndarray],
    quant=None,
) -> trt.ITensor:
    # FP32 builds keep the FFN up projection, GELU, and down projection in FP32; FP16 builds run
    # both projections in FP16 and keep GELU and the residual add in FP32.
    inter = _linear(
        network,
        x,
        tensors[f"{prefix}.intermediate.dense.weight"],
        tensors[f"{prefix}.intermediate.dense.bias"],
        compute_dtype,
        keepalive,
        f"{prefix}.inter",
        quant,
        f"{prefix}.intermediate.dense",
    )
    act = _gelu_erf_fp32(network, inter, keepalive, f"{prefix}.gelu")
    out = _linear(
        network,
        act,
        tensors[f"{prefix}.output.dense.weight"],
        tensors[f"{prefix}.output.dense.bias"],
        compute_dtype,
        keepalive,
        f"{prefix}.out",
        quant,
        f"{prefix}.output.dense",
    )
    out32 = _cast(network, out, trt.DataType.FLOAT, f"{prefix}.out_fp32")
    x32 = _cast(network, x, trt.DataType.FLOAT, f"{prefix}.x_fp32")
    added = network.add_elementwise(out32, x32, trt.ElementWiseOperation.SUM)
    added.name = f"{prefix}.ffn_add"
    return _layernorm_fp32(
        network,
        added.get_output(0),
        tensors[f"{prefix}.output.LayerNorm.weight"],
        tensors[f"{prefix}.output.LayerNorm.bias"],
        eps,
        keepalive,
        f"{prefix}.ffn_ln",
        compute_dtype,
    )


def _slice_cls_token_2d(
    network: trt.INetworkDefinition, x_3d: trt.ITensor, hidden_size: int, name: str
) -> trt.ITensor:
    sl = network.add_slice(x_3d, (0, 0, 0), (1, 1, hidden_size), (1, 1, 1))
    sl.name = f"{name}.slice_cls"
    sh = network.add_shuffle(sl.get_output(0))
    sh.reshape_dims = (1, hidden_size)
    sh.name = f"{name}.squeeze_cls"
    return sh.get_output(0)


def build_vision_network(
    network: trt.INetworkDefinition,
    cfg: BridgeTowerConfig,
    weights: LoadedWeights,
    precision: str,
    keepalive: list[np.ndarray],
    quant=None,
) -> None:
    compute_dtype = _PRECISIONS[precision]
    tensors = weights.tensors
    v = cfg.vision
    d = cfg.hidden_size
    num_heads = v.num_attention_heads
    head_dim = v.hidden_size // num_heads
    n_img = v.num_positions

    pixel_values = network.add_input("pixel_values", trt.DataType.FLOAT, (1, 3, v.image_size, v.image_size))
    # Keep patch embedding conv in FP32 so extreme valid image_std values cannot overflow FP16
    # before ln_pre normalizes the embeddings.
    patch_w = np.ascontiguousarray(
        tensors["vision_model.visual.embeddings.patch_embedding.weight"],
        dtype=np.float32,
    )
    keepalive.append(patch_w)
    conv = network.add_convolution_nd(
        pixel_values, v.hidden_size, (v.patch_size, v.patch_size), trt.Weights(patch_w)
    )
    conv.stride_nd = (v.patch_size, v.patch_size)
    conv.name = "vision.patch_embed"
    patch_sh = network.add_shuffle(conv.get_output(0))
    patch_sh.reshape_dims = (1, v.hidden_size, v.num_patches)
    patch_sh.second_transpose = (0, 2, 1)
    patch_sh.name = "vision.patch_flatten"
    patch_fp32 = patch_sh.get_output(0)

    cls_emb = _const(
        network,
        tensors["vision_model.visual.embeddings.class_embedding"].reshape(1, 1, v.hidden_size),
        trt.DataType.FLOAT,
        keepalive,
        "vision.cls_emb",
    )
    cat = network.add_concatenation([cls_emb, patch_fp32])
    cat.axis = 1
    cat.name = "vision.cat_cls"
    pos_emb = _const(
        network,
        tensors["vision_model.visual.embeddings.position_embedding.weight"].reshape(
            1, n_img, v.hidden_size
        ),
        trt.DataType.FLOAT,
        keepalive,
        "vision.pos_emb",
    )
    emb = network.add_elementwise(cat.get_output(0), pos_emb, trt.ElementWiseOperation.SUM)
    emb.name = "vision.add_pos"
    h = _layernorm_fp32(
        network,
        emb.get_output(0),
        tensors["vision_model.visual.ln_pre.weight"],
        tensors["vision_model.visual.ln_pre.bias"],
        v.layer_norm_eps,
        keepalive,
        "vision.ln_pre",
        compute_dtype,
    )

    split_index = cfg.split_index
    img_tok_type = _const(
        network,
        tensors["token_type_embeddings.weight"][1:2].reshape(1, 1, d),
        trt.DataType.FLOAT,
        keepalive,
        "vision.img_tok_type",
    )
    bridge_outputs: list[trt.ITensor] = []
    last_transformed: trt.ITensor | None = None

    for idx in range(v.effective_layers):
        p = f"vision_model.visual.transformer.resblocks.{idx}"
        ln1 = _layernorm_fp32(
            network,
            h,
            tensors[f"{p}.ln_1.weight"],
            tensors[f"{p}.ln_1.bias"],
            v.layer_norm_eps,
            keepalive,
            f"{p}.ln1",
            compute_dtype,
        )
        qkv = _linear(
            network,
            ln1,
            tensors[f"{p}.attn.in_proj_weight"],
            tensors[f"{p}.attn.in_proj_bias"],
            compute_dtype,
            keepalive,
            f"{p}.qkv",
            quant,
            f"{p}.attn.in_proj",
        )
        q_sl = network.add_slice(qkv, (0, 0, 0), (1, n_img, v.hidden_size), (1, 1, 1))
        k_sl = network.add_slice(qkv, (0, 0, v.hidden_size), (1, n_img, v.hidden_size), (1, 1, 1))
        v_sl = network.add_slice(qkv, (0, 0, 2 * v.hidden_size), (1, n_img, v.hidden_size), (1, 1, 1))
        q_sl.name, k_sl.name, v_sl.name = f"{p}.q_slice", f"{p}.k_slice", f"{p}.v_slice"

        q_h = _reshape_bshd_to_bhsd(network, q_sl.get_output(0), num_heads, head_dim, keepalive, f"{p}.q")
        k_h = _reshape_bshd_to_bhsd(network, k_sl.get_output(0), num_heads, head_dim, keepalive, f"{p}.k")
        v_h = _reshape_bshd_to_bhsd(network, v_sl.get_output(0), num_heads, head_dim, keepalive, f"{p}.v")
        ctx_h = _attention_fp32(
            network, q_h, k_h, v_h, head_dim, None, keepalive, f"{p}.attn", compute_dtype
        )
        ctx = _reshape_bhsd_to_bsd(network, ctx_h, h, v.hidden_size, keepalive, f"{p}.ctx")
        attn_out = _linear(
            network,
            ctx,
            tensors[f"{p}.attn.out_proj.weight"],
            tensors[f"{p}.attn.out_proj.bias"],
            compute_dtype,
            keepalive,
            f"{p}.out_proj",
            quant,
            f"{p}.attn.out_proj",
        )
        attn_out32 = _cast(network, attn_out, trt.DataType.FLOAT, f"{p}.attn_out_fp32")
        res1 = network.add_elementwise(h, attn_out32, trt.ElementWiseOperation.SUM)
        res1.name = f"{p}.res1"
        h_res1 = res1.get_output(0)

        ln2 = _layernorm_fp32(
            network,
            h_res1,
            tensors[f"{p}.ln_2.weight"],
            tensors[f"{p}.ln_2.bias"],
            v.layer_norm_eps,
            keepalive,
            f"{p}.ln2",
            compute_dtype,
        )
        # QuickGELU and the residual adds stay FP32 in every build.
        fc1 = _linear(
            network,
            ln2,
            tensors[f"{p}.mlp.c_fc.weight"],
            tensors[f"{p}.mlp.c_fc.bias"],
            compute_dtype,
            keepalive,
            f"{p}.c_fc",
            quant,
            f"{p}.mlp.c_fc",
        )
        act = _quick_gelu_fp32(network, fc1, keepalive, f"{p}.qgelu")
        fc2 = _linear(
            network,
            act,
            tensors[f"{p}.mlp.c_proj.weight"],
            tensors[f"{p}.mlp.c_proj.bias"],
            compute_dtype,
            keepalive,
            f"{p}.c_proj",
            quant,
            f"{p}.mlp.c_proj",
        )
        fc2_32 = _cast(network, fc2, trt.DataType.FLOAT, f"{p}.c_proj_fp32")
        res2 = network.add_elementwise(h_res1, fc2_32, trt.ElementWiseOperation.SUM)
        res2.name = f"{p}.res2"
        h = res2.get_output(0)

        if idx >= split_index - 1:
            bridge_idx = idx - (split_index - 1)
            post = _layernorm_fp32(
                network,
                h,
                tensors["vision_model.visual.ln_post.weight"],
                tensors["vision_model.visual.ln_post.bias"],
                v.layer_norm_eps,
                keepalive,
                f"vision.ln_post.{bridge_idx}",
                compute_dtype,
            )
            t_prefix = (
                "cross_modal_image_transform"
                if cfg.share_cross_modal_transformer_layers
                else f"cross_modal_image_transform.{bridge_idx}"
            )
            proj = _linear(
                network,
                post,
                tensors[f"{t_prefix}.weight"],
                tensors[f"{t_prefix}.bias"],
                compute_dtype,
                keepalive,
                f"vision.cm_proj.{bridge_idx}",
            )
            proj32 = _cast(network, proj, trt.DataType.FLOAT, f"vision.cm_proj_fp32.{bridge_idx}")
            with_tt = network.add_elementwise(proj32, img_tok_type, trt.ElementWiseOperation.SUM)
            with_tt.name = f"vision.add_tt.{bridge_idx}"
            last_transformed = with_tt.get_output(0)
            unsq = network.add_shuffle(last_transformed)
            unsq.reshape_dims = (1, 1, n_img, d)
            unsq.name = f"vision.unsq.{bridge_idx}"
            bridge_outputs.append(unsq.get_output(0))

    stack = network.add_concatenation(bridge_outputs)
    stack.axis = 1
    stack.name = "vision.image_bridge_cat"
    image_bridge = stack.get_output(0)
    image_bridge.name = "image_bridge"
    network.mark_output(image_bridge)

    if weights.has_itc_heads:
        assert last_transformed is not None
        cls_feat = _slice_cls_token_2d(network, last_transformed, d, "vision.itc")
        img_emb = _linear(
            network,
            cls_feat,
            tensors["itc_image_head.fc.weight"],
            tensors["itc_image_head.fc.bias"],
            trt.DataType.FLOAT,
            keepalive,
            "vision.itc_image_head",
        )
        img_emb.name = "image_embed_raw"
        network.mark_output(img_emb)


def build_text_network(
    network: trt.INetworkDefinition,
    cfg: BridgeTowerConfig,
    weights: LoadedWeights,
    precision: str,
    keepalive: list[np.ndarray],
    quant=None,
) -> None:
    compute_dtype = _PRECISIONS[precision]
    tensors = weights.tensors
    t = cfg.text
    d = cfg.hidden_size

    input_ids = network.add_input("input_ids", trt.DataType.INT32, (1, -1))
    position_ids = network.add_input("position_ids", trt.DataType.INT32, (1, -1))
    attention_mask = network.add_input("attention_mask", trt.DataType.INT32, (1, -1))

    word_table = _const(
        network,
        tensors["text_model.embeddings.word_embeddings.weight"],
        trt.DataType.FLOAT,
        keepalive,
        "text.word_emb_table",
    )
    pos_table = _const(
        network,
        tensors["text_model.embeddings.position_embeddings.weight"],
        trt.DataType.FLOAT,
        keepalive,
        "text.pos_emb_table",
    )
    tok_type0 = _const(
        network,
        tensors["text_model.embeddings.token_type_embeddings.weight"][0:1].reshape(1, 1, t.hidden_size),
        trt.DataType.FLOAT,
        keepalive,
        "text.emb_tok_type0",
    )
    g_word = network.add_gather(word_table, input_ids, axis=0)
    g_word.name = "text.gather_word"
    g_pos = network.add_gather(pos_table, position_ids, axis=0)
    g_pos.name = "text.gather_pos"
    sum1 = network.add_elementwise(g_word.get_output(0), tok_type0, trt.ElementWiseOperation.SUM)
    sum1.name = "text.emb_add_tt"
    sum2 = network.add_elementwise(sum1.get_output(0), g_pos.get_output(0), trt.ElementWiseOperation.SUM)
    sum2.name = "text.emb_add_pos"
    h = _layernorm_fp32(
        network,
        sum2.get_output(0),
        tensors["text_model.embeddings.LayerNorm.weight"],
        tensors["text_model.embeddings.LayerNorm.bias"],
        t.layer_norm_eps,
        keepalive,
        "text.emb_ln",
        compute_dtype,
    )

    key_mask_bool_4d = _make_key_mask_bool_4d(network, attention_mask, keepalive, "text.mask")
    split_index = cfg.split_index
    cm_tok_type0 = _const(
        network,
        tensors["token_type_embeddings.weight"][0:1].reshape(1, 1, d),
        trt.DataType.FLOAT,
        keepalive,
        "text.cm_tok_type0",
    )
    bridge_outputs: list[trt.ITensor] = []

    for idx in range(t.num_hidden_layers):
        p = f"text_model.encoder.layer.{idx}"
        h_attn = _bert_attention_block(
            network,
            h,
            h,
            tensors,
            f"{p}.attention",
            t.num_attention_heads,
            t.hidden_size,
            t.layer_norm_eps,
            key_mask_bool_4d,
            compute_dtype,
            keepalive,
            quant,
        )
        h = _bert_ffn_block(
            network, h_attn, tensors, p, t.layer_norm_eps, compute_dtype, keepalive, quant
        )

        if idx >= split_index - 1:
            bridge_idx = idx - (split_index - 1)
            t_prefix = (
                "cross_modal_text_transform"
                if cfg.share_cross_modal_transformer_layers
                else f"cross_modal_text_transform.{bridge_idx}"
            )
            proj = _linear(
                network,
                h,
                tensors[f"{t_prefix}.weight"],
                tensors[f"{t_prefix}.bias"],
                compute_dtype,
                keepalive,
                f"text.cm_proj.{bridge_idx}",
            )
            proj32 = _cast(network, proj, trt.DataType.FLOAT, f"text.cm_proj_fp32.{bridge_idx}")
            with_tt = network.add_elementwise(proj32, cm_tok_type0, trt.ElementWiseOperation.SUM)
            with_tt.name = f"text.add_tt.{bridge_idx}"
            unsq = network.add_shuffle(with_tt.get_output(0))
            seq_len = _dynamic_seq_len_1d(network, h, f"text.unsq.{bridge_idx}")
            c_11 = _const(
                network, np.array([1, 1], dtype=np.int64), trt.DataType.INT64, keepalive, f"text.c11.{bridge_idx}"
            )
            c_d = _const(
                network, np.array([d], dtype=np.int64), trt.DataType.INT64, keepalive, f"text.cd.{bridge_idx}"
            )
            shape4 = network.add_concatenation([c_11, seq_len, c_d])
            shape4.axis = 0
            shape4.name = f"text.shape4.{bridge_idx}"
            unsq.set_input(1, shape4.get_output(0))
            unsq.name = f"text.unsq_sh.{bridge_idx}"
            bridge_outputs.append(unsq.get_output(0))

    stack = network.add_concatenation(bridge_outputs)
    stack.axis = 1
    stack.name = "text.text_bridge_cat"
    text_bridge = stack.get_output(0)
    text_bridge.name = "text_bridge"
    network.mark_output(text_bridge)

    if weights.has_itc_heads:
        # BridgeTowerForContrastiveLearning applies itc_text_head to the raw final text CLS state.
        cls_feat = _slice_cls_token_2d(network, h, t.hidden_size, "text.itc")
        txt_emb = _linear(
            network,
            cls_feat,
            tensors["itc_text_head.fc.weight"],
            tensors["itc_text_head.fc.bias"],
            trt.DataType.FLOAT,
            keepalive,
            "text.itc_text_head",
        )
        txt_emb.name = "text_embed_raw"
        network.mark_output(txt_emb)


def _slice_bridge_level(
    network: trt.INetworkDefinition,
    bridge_4d: trt.ITensor,
    level: int,
    hidden_size: int,
    keepalive: list[np.ndarray],
    name: str,
) -> trt.ITensor:
    if bridge_4d.shape[2] >= 0:
        n_tok = bridge_4d.shape[2]
        sl = network.add_slice(bridge_4d, (0, level, 0, 0), (1, 1, n_tok, hidden_size), (1, 1, 1, 1))
        sl.name = f"{name}.slice"
        sh = network.add_shuffle(sl.get_output(0))
        sh.reshape_dims = (1, n_tok, hidden_size)
        sh.name = f"{name}.squeeze"
        return sh.get_output(0)

    shape4 = network.add_shape(bridge_4d)
    shape4.name = f"{name}.shape4"
    seq_len = network.add_slice(shape4.get_output(0), (2,), (1,), (1,))
    seq_len.name = f"{name}.seq_len"
    c_11 = _const(network, np.array([1, 1], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.c11")
    c_1 = _const(network, np.array([1], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.c1")
    c_d = _const(network, np.array([hidden_size], dtype=np.int64), trt.DataType.INT64, keepalive, f"{name}.cd")
    size4 = network.add_concatenation([c_11, seq_len.get_output(0), c_d])
    size4.axis = 0
    size4.name = f"{name}.size4"
    sl = network.add_slice(bridge_4d, (0, level, 0, 0), (1, 1, 1, hidden_size), (1, 1, 1, 1))
    sl.set_input(2, size4.get_output(0))
    sl.name = f"{name}.slice"

    size3 = network.add_concatenation([c_1, seq_len.get_output(0), c_d])
    size3.axis = 0
    size3.name = f"{name}.size3"
    sh = network.add_shuffle(sl.get_output(0))
    sh.set_input(1, size3.get_output(0))
    sh.name = f"{name}.squeeze"
    return sh.get_output(0)


def _link_tower_fp32(
    network: trt.INetworkDefinition,
    unimodal_states: trt.ITensor,
    cross_states: trt.ITensor,
    cfg: BridgeTowerConfig,
    tensors: dict[str, np.ndarray],
    prefix: str,
    keepalive: list[np.ndarray],
    compute_dtype: trt.DataType = trt.DataType.FLOAT,
) -> trt.ITensor:
    if cfg.link_tower_type == "add":
        combined = network.add_elementwise(unimodal_states, cross_states, trt.ElementWiseOperation.SUM)
        combined.name = f"{prefix}.add"
        fused = combined.get_output(0)
    elif cfg.link_tower_type == "scaled_add":
        sf = _const(
            network,
            tensors[f"{prefix}.scaled_factor"].reshape(1, 1, 1),
            trt.DataType.FLOAT,
            keepalive,
            f"{prefix}.sf",
        )
        scaled = network.add_elementwise(unimodal_states, sf, trt.ElementWiseOperation.PROD)
        scaled.name = f"{prefix}.scale"
        combined = network.add_elementwise(scaled.get_output(0), cross_states, trt.ElementWiseOperation.SUM)
        combined.name = f"{prefix}.add"
        fused = combined.get_output(0)
    elif cfg.link_tower_type == "interpolate":
        beta_val = float(tensors[f"{prefix}.beta"].item())
        beta = _const(
            network, np.full((1, 1, 1), beta_val, dtype=np.float32), trt.DataType.FLOAT, keepalive, f"{prefix}.beta"
        )
        one_m_beta = _const(
            network,
            np.full((1, 1, 1), 1.0 - beta_val, dtype=np.float32),
            trt.DataType.FLOAT,
            keepalive,
            f"{prefix}.one_m_beta",
        )
        a = network.add_elementwise(unimodal_states, one_m_beta, trt.ElementWiseOperation.PROD)
        b = network.add_elementwise(cross_states, beta, trt.ElementWiseOperation.PROD)
        a.name, b.name = f"{prefix}.mul_u", f"{prefix}.mul_c"
        combined = network.add_elementwise(a.get_output(0), b.get_output(0), trt.ElementWiseOperation.SUM)
        combined.name = f"{prefix}.add"
        fused = combined.get_output(0)
    else:
        raise NotImplementedError(f"Unsupported link_tower_type: {cfg.link_tower_type!r}")
    return _layernorm_fp32(
        network,
        fused,
        tensors[f"{prefix}.LayerNorm.weight"],
        tensors[f"{prefix}.LayerNorm.bias"],
        cfg.layer_norm_eps,
        keepalive,
        f"{prefix}.ln",
        compute_dtype,
    )


def _cross_modal_layer(
    network: trt.INetworkDefinition,
    hidden_states: trt.ITensor,
    encoder_hidden_states: trt.ITensor,
    tensors: dict[str, np.ndarray],
    prefix: str,
    cfg: BridgeTowerConfig,
    self_mask_bool_4d: trt.ITensor | None,
    cross_mask_bool_4d: trt.ITensor | None,
    compute_dtype: trt.DataType,
    keepalive: list[np.ndarray],
    quant=None,
) -> trt.ITensor:
    sa = _bert_attention_block(
        network,
        hidden_states,
        hidden_states,
        tensors,
        f"{prefix}.attention",
        cfg.num_attention_heads,
        cfg.hidden_size,
        cfg.text.layer_norm_eps,
        self_mask_bool_4d,
        compute_dtype,
        keepalive,
        quant,
    )
    ca = _bert_attention_block(
        network,
        sa,
        encoder_hidden_states,
        tensors,
        f"{prefix}.crossattention",
        cfg.num_attention_heads,
        cfg.hidden_size,
        cfg.text.layer_norm_eps,
        cross_mask_bool_4d,
        compute_dtype,
        keepalive,
        quant,
    )
    return _bert_ffn_block(
        network, ca, tensors, prefix, cfg.text.layer_norm_eps, compute_dtype, keepalive, quant
    )


def build_cross_modal_network(
    network: trt.INetworkDefinition,
    cfg: BridgeTowerConfig,
    weights: LoadedWeights,
    precision: str,
    keepalive: list[np.ndarray],
    quant=None,
) -> None:
    compute_dtype = _PRECISIONS[precision]
    tensors = weights.tensors
    d = cfg.hidden_size
    k_layers = cfg.num_hidden_layers
    n_img = cfg.vision.num_positions

    image_bridge = network.add_input("image_bridge", trt.DataType.FLOAT, (1, k_layers, n_img, d))
    text_bridge = network.add_input("text_bridge", trt.DataType.FLOAT, (1, k_layers, -1, d))
    attention_mask = network.add_input("attention_mask", trt.DataType.INT32, (1, -1))

    text_mask_bool_4d = _make_key_mask_bool_4d(network, attention_mask, keepalive, "cm.text_mask")

    txt_0 = _slice_bridge_level(network, text_bridge, 0, d, keepalive, "cm.txt_0")
    img_0 = _slice_bridge_level(network, image_bridge, 0, d, keepalive, "cm.img_0")
    cross_txt = _layernorm_fp32(
        network,
        txt_0,
        tensors["cross_modal_text_layernorm.weight"],
        tensors["cross_modal_text_layernorm.bias"],
        cfg.layer_norm_eps,
        keepalive,
        "cm.txt_ln0",
        compute_dtype,
    )
    cross_img = _layernorm_fp32(
        network,
        img_0,
        tensors["cross_modal_image_layernorm.weight"],
        tensors["cross_modal_image_layernorm.bias"],
        cfg.layer_norm_eps,
        keepalive,
        "cm.img_ln0",
        compute_dtype,
    )

    next_txt = _cross_modal_layer(
        network,
        cross_txt,
        cross_img,
        tensors,
        "cross_modal_text_layers.0",
        cfg,
        text_mask_bool_4d,
        None,
        compute_dtype,
        keepalive,
        quant,
    )
    next_img = _cross_modal_layer(
        network,
        cross_img,
        cross_txt,
        tensors,
        "cross_modal_image_layers.0",
        cfg,
        None,
        text_mask_bool_4d,
        compute_dtype,
        keepalive,
        quant,
    )
    cross_txt, cross_img = next_txt, next_img

    for k in range(1, k_layers):
        link_idx = k - 1
        txt_k = _slice_bridge_level(network, text_bridge, k, d, keepalive, f"cm.txt_{k}")
        img_k = _slice_bridge_level(network, image_bridge, k, d, keepalive, f"cm.img_{k}")
        txt_link_prefix = (
            "cross_modal_text_link_tower"
            if cfg.share_link_tower_layers
            else f"cross_modal_text_link_tower.{link_idx}"
        )
        img_link_prefix = (
            "cross_modal_image_link_tower"
            if cfg.share_link_tower_layers
            else f"cross_modal_image_link_tower.{link_idx}"
        )
        cross_txt_in = _link_tower_fp32(
            network, txt_k, cross_txt, cfg, tensors, txt_link_prefix, keepalive, compute_dtype
        )
        cross_img_in = _link_tower_fp32(
            network, img_k, cross_img, cfg, tensors, img_link_prefix, keepalive, compute_dtype
        )
        next_txt = _cross_modal_layer(
            network,
            cross_txt_in,
            cross_img_in,
            tensors,
            f"cross_modal_text_layers.{k}",
            cfg,
            text_mask_bool_4d,
            None,
            compute_dtype,
            keepalive,
            quant,
        )
        next_img = _cross_modal_layer(
            network,
            cross_img_in,
            cross_txt_in,
            tensors,
            f"cross_modal_image_layers.{k}",
            cfg,
            None,
            text_mask_bool_4d,
            compute_dtype,
            keepalive,
            quant,
        )
        cross_txt, cross_img = next_txt, next_img

    cls_txt_in = _slice_cls_token_2d(network, cross_txt, d, "cm.pool_txt")
    cls_img_in = _slice_cls_token_2d(network, cross_img, d, "cm.pool_img")
    cls_txt_fc = _linear(
        network,
        cls_txt_in,
        tensors["cross_modal_text_pooler.dense.weight"],
        tensors["cross_modal_text_pooler.dense.bias"],
        trt.DataType.FLOAT,
        keepalive,
        "cm.pool_txt_fc",
    )
    cls_img_fc = _linear(
        network,
        cls_img_in,
        tensors["cross_modal_image_pooler.dense.weight"],
        tensors["cross_modal_image_pooler.dense.bias"],
        trt.DataType.FLOAT,
        keepalive,
        "cm.pool_img_fc",
    )
    cls_txt = network.add_activation(cls_txt_fc, trt.ActivationType.TANH)
    cls_img = network.add_activation(cls_img_fc, trt.ActivationType.TANH)
    cls_txt.name, cls_img.name = "cm.pool_txt_tanh", "cm.pool_img_tanh"

    pool_cat = network.add_concatenation([cls_txt.get_output(0), cls_img.get_output(0)])
    pool_cat.axis = 1
    pool_cat.name = "cm.pooler_cat"
    pooler_output = pool_cat.get_output(0)
    pooler_output.name = "pooler_output"
    network.mark_output(pooler_output)

    if weights.has_itc_heads:
        cross_emb = _linear(
            network,
            pooler_output,
            tensors["itc_cross_modal_head.fc.weight"],
            tensors["itc_cross_modal_head.fc.bias"],
            trt.DataType.FLOAT,
            keepalive,
            "cm.itc_cross_modal_head",
        )
        cross_emb.name = "cross_embed_raw"
        network.mark_output(cross_emb)

    if weights.has_itm_head:
        itm_logits = _linear(
            network,
            pooler_output,
            tensors["itm_score.fc.weight"],
            tensors["itm_score.fc.bias"],
            trt.DataType.FLOAT,
            keepalive,
            "cm.itm_score",
        )
        itm_logits.name = "itm_logits"
        network.mark_output(itm_logits)


def serialize_engine(
    builder: trt.Builder,
    network: trt.INetworkDefinition,
    *,
    profile_shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None,
    quant=None,
) -> bytes:
    config = builder.create_builder_config()
    if config is None:
        raise RuntimeError("TensorRT failed to create BuilderConfig")
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    if profile_shapes:
        profile = builder.create_optimization_profile()
        for name, (min_shape, opt_shape, max_shape) in profile_shapes.items():
            profile.set_shape(name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build BridgeTower engine")
    return bytes(plan)
