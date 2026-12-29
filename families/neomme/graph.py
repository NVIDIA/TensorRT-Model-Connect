# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph construction for NeoMME."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import tensorrt as trt

from .config import NeoMMEModelConfig, RopeSpec

if TYPE_CHECKING:
    from .quantization import FP8Projection, NeoMMEQuantContext

_TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
_FLOAT32_MIN = float(np.finfo(np.float32).min)
_WEIGHT_DTYPES = {
    "fp32": trt.float32,
    "fp16": trt.float16,
    "bf16": trt.bfloat16,
}
# Output type of the FP8 Dequantize layers (and so of the FP8 GEMM) in a bf16 engine.
_FP8_GEMM_DTYPE = trt.bfloat16


def _scale_mlp_bucket_residual(
    g: _Graph, part: trt.ITensor, res_mult_val: float, s_exp: int, w_global_exp: int = 0
) -> trt.ITensor:
    """Apply res_mult * 2^(2 * s_exp + w_global_exp) by combining exponents in float64."""
    if res_mult_val == 0.0:
        return g.mul(part, g.const_f32(0.0, shape=(1, 1)))
    sign = -1.0 if res_mult_val < 0.0 else 1.0
    mant, rm_exp = math.frexp(abs(float(res_mult_val)))
    tot_exp = rm_exp + 2 * s_exp + w_global_exp
    if -120 <= tot_exp <= 120:
        combined = float(math.ldexp(sign * mant, tot_exp))
        return g.mul(part, g.const_f32(combined, shape=(1, 1)))
    # Factor arbitrary exponents (even |tot_exp| > 360) into bounded |step| <= 100 FP32 constants
    # so an inactive bucket never multiplies 0.0 by Inf.
    rem = tot_exp
    first_step = max(-100, min(100, rem))
    cur = g.mul(part, g.const_f32(float(math.ldexp(sign * mant, first_step)), shape=(1, 1)))
    rem -= first_step
    while rem != 0:
        step = max(-100, min(100, rem))
        cur = g.mul(cur, g.const_f32(float(math.ldexp(1.0, step)), shape=(1, 1)))
        rem -= step
    return cur


def _quantize_weight_to_precision(values: np.ndarray, precision: str) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if precision == "fp32":
        return arr
    if precision == "fp16":
        return np.ascontiguousarray(arr.astype(np.float16).astype(np.float32))
    # IEEE-754 round-to-nearest-even float32 -> bfloat16 on uint32 bit representation.
    u32 = arr.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.ascontiguousarray(rounded.view(np.float32))


class _Graph:
    def __init__(
        self,
        network: trt.INetworkDefinition,
        precision: str,
        keep_alive: list[np.ndarray] | None = None,
    ) -> None:
        self.net = network
        self.precision = precision
        self.weight_dtype = _WEIGHT_DTYPES[precision]
        # trt.Weights built from a raw pointer does not own its buffer: an FP8 build passes a
        # list that lives until the engine is built.
        self._keep: list[np.ndarray] = [] if keep_alive is None else keep_alive

    def const_f32(
        self, values: np.ndarray | float, *, shape: tuple[int, ...] | None = None
    ) -> trt.ITensor:
        arr = np.asarray(values, dtype=np.float32)
        if shape is not None:
            arr = arr.reshape(shape)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        self._keep.append(arr)
        return self.net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def const_weight(
        self, values: np.ndarray, *, shape: tuple[int, ...] | None = None
    ) -> trt.ITensor:
        tensor = self.const_f32(values, shape=shape)
        return self.cast(tensor, self.weight_dtype)

    def const_i32(
        self, values: np.ndarray | list[int] | int, *, shape: tuple[int, ...] | None = None
    ) -> trt.ITensor:
        arr = np.asarray(values, dtype=np.int32)
        if shape is not None:
            arr = arr.reshape(shape)
        if arr.ndim > 0 and not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.int32)
        self._keep.append(arr)
        return self.net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def const_i64(
        self, values: np.ndarray | list[int] | int, *, shape: tuple[int, ...] | None = None
    ) -> trt.ITensor:
        arr = np.asarray(values, dtype=np.int64)
        if shape is not None:
            arr = arr.reshape(shape)
        if arr.ndim > 0 and not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.int64)
        self._keep.append(arr)
        return self.net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def ew(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.ew(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.ew(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.ew(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.ew(a, b, trt.ElementWiseOperation.DIV)

    def reshape(
        self,
        tensor: trt.ITensor,
        dims: tuple[int, ...],
        *,
        second_transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        shuf = self.net.add_shuffle(tensor)
        shuf.reshape_dims = dims
        if second_transpose is not None:
            shuf.second_transpose = second_transpose
        return shuf.get_output(0)

    def reshape_dynamic(
        self,
        tensor: trt.ITensor,
        shape_tensor: trt.ITensor,
        *,
        second_transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        shuf = self.net.add_shuffle(tensor)
        shuf.set_input(1, shape_tensor)
        if second_transpose is not None:
            shuf.second_transpose = second_transpose
        return shuf.get_output(0)

    def linear_f32(
        self,
        inp_f32: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        fp32_accum: bool = False,
    ) -> trt.ITensor:
        rank = len(inp_f32.shape)
        w_shape = (1,) * (rank - 2) + tuple(weight.shape)
        w_const = self.const_weight(weight, shape=w_shape)
        if self.precision == "fp32" or fp32_accum:
            lhs = inp_f32
            rhs = self.cast(w_const, trt.float32)
        else:
            lhs = self.cast(inp_f32, self.weight_dtype)
            rhs = w_const
        out = self.net.add_matrix_multiply(
            lhs, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        out_f32 = self.cast(out, trt.float32)
        if bias is not None:
            b_shape = (1,) * (rank - 1) + (bias.shape[0],)
            out_f32 = self.add(out_f32, self.const_f32(bias, shape=b_shape))
        return out_f32

    def scale_const(self, value: float, dtype: trt.DataType) -> trt.ITensor:
        """One-element Q/DQ scale constant stored in ``dtype`` (float32 or bfloat16)."""
        arr = np.asarray([value], dtype=np.float32)
        if dtype == trt.bfloat16:
            import ml_dtypes

            arr = arr.astype(ml_dtypes.bfloat16).view(np.uint16)
        self._keep.append(arr)
        return self.net.add_constant((1,), trt.Weights(dtype, arr.ctypes.data, 1)).get_output(0)

    def linear_fp8(
        self, inp_f32: trt.ITensor, proj: FP8Projection, bias: np.ndarray | None = None
    ) -> trt.ITensor:
        """``inp @ W^T (+ bias)`` with an FP8 weight and a static FP8 input scale; fp32 output."""
        rank = len(inp_f32.shape)
        n, k = proj.packed.shape
        self._keep.append(proj.packed)
        w_fp8 = self.net.add_constant(
            (1,) * (rank - 2) + (n, k),
            trt.Weights(trt.DataType.FP8, proj.packed.ctypes.data, n * k),
        ).get_output(0)
        w_dq = self.net.add_dequantize(
            w_fp8, self.scale_const(proj.weight_scale, _FP8_GEMM_DTYPE), _FP8_GEMM_DTYPE
        ).get_output(0)
        a_q = self.net.add_quantize(
            inp_f32, self.scale_const(proj.input_scale, trt.float32), trt.DataType.FP8
        ).get_output(0)
        a_dq = self.net.add_dequantize(
            a_q, self.scale_const(proj.input_scale, _FP8_GEMM_DTYPE), _FP8_GEMM_DTYPE
        ).get_output(0)
        out = self.net.add_matrix_multiply(
            a_dq, trt.MatrixOperation.NONE, w_dq, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        out_f32 = self.cast(out, trt.float32)
        if bias is not None:
            b_shape = (1,) * (rank - 1) + (bias.shape[0],)
            out_f32 = self.add(out_f32, self.const_f32(bias, shape=b_shape))
        return out_f32

    def rms_norm_f32(self, inp_f32: trt.ITensor, eps: float) -> trt.ITensor:
        rank = len(inp_f32.shape)
        axis_mask = 1 << (rank - 1)
        # Scale by max(|x|, 1.0) so x^2 never overflows float32 (~1.84e19) into 0-output collapse.
        abs_x = self.net.add_unary(inp_f32, trt.UnaryOperation.ABS).get_output(0)
        max_abs = self.net.add_reduce(abs_x, trt.ReduceOperation.MAX, axis_mask, True).get_output(0)
        min_scale = float(max(math.sqrt(eps), float.fromhex("0x1.0p-120")))
        scale = self.ew(
            max_abs, self.const_f32(min_scale, shape=(1,) * rank), trt.ElementWiseOperation.MAX
        )
        scaled_x = self.div(inp_f32, scale)
        mean_sq = self.net.add_reduce(
            self.mul(scaled_x, scaled_x), trt.ReduceOperation.AVG, axis_mask, True
        ).get_output(0)
        sqrt_eps = self.const_f32(float(math.sqrt(eps)), shape=(1,) * rank)
        r_eps = self.div(sqrt_eps, scale)
        eps_scaled = self.mul(r_eps, r_eps)
        denom = self.ew(
            self.net.add_unary(self.add(mean_sq, eps_scaled), trt.UnaryOperation.SQRT).get_output(
                0
            ),
            self.const_f32(float.fromhex("0x1.0p-120"), shape=(1,) * rank),
            trt.ElementWiseOperation.MAX,
        )
        return self.div(scaled_x, denom)

    def layer_norm_f32(
        self, inp_f32: trt.ITensor, weight: np.ndarray, bias: np.ndarray, eps: float
    ) -> trt.ITensor:
        rank = len(inp_f32.shape)
        axis_mask = 1 << (rank - 1)
        # Scale input BEFORE computing mean and centered differences so [3e38, -3e38] never overflows,
        # and floor std_scaled at 1e-20 so a constant 3e38 patch yields 0 / 1e-20 = 0 + bias cleanly.
        abs_x = self.net.add_unary(inp_f32, trt.UnaryOperation.ABS).get_output(0)
        max_abs = self.net.add_reduce(abs_x, trt.ReduceOperation.MAX, axis_mask, True).get_output(0)
        scale = self.ew(max_abs, self.const_f32(1.0, shape=(1,) * rank), trt.ElementWiseOperation.MAX)
        scaled_x = self.div(inp_f32, scale)
        mean_s = self.net.add_reduce(scaled_x, trt.ReduceOperation.AVG, axis_mask, True).get_output(0)
        centered_s = self.sub(scaled_x, mean_s)
        var_scaled = self.net.add_reduce(
            self.mul(centered_s, centered_s), trt.ReduceOperation.AVG, axis_mask, True
        ).get_output(0)
        eps_scaled = self.div(
            self.div(self.const_f32(eps, shape=(1,) * rank), scale), scale
        )
        std_scaled = self.ew(
            self.net.add_unary(
                self.add(var_scaled, eps_scaled), trt.UnaryOperation.SQRT
            ).get_output(0),
            self.const_f32(1e-20, shape=(1,) * rank),
            trt.ElementWiseOperation.MAX,
        )
        normed = self.div(centered_s, std_scaled)
        param_shape = (1,) * (rank - 1) + (weight.shape[0],)
        scaled = self.mul(normed, self.const_f32(weight, shape=param_shape))
        return self.add(scaled, self.const_f32(bias, shape=param_shape))

    def gelu_erf_f32(self, inp_f32: trt.ITensor) -> trt.ITensor:
        return self.net.add_activation(inp_f32, trt.ActivationType.GELU_ERF).get_output(0)

    def relu2_f32(self, inp_f32: trt.ITensor) -> trt.ITensor:
        """Compute max(x, 0)^2 in FP32 so x >= 256 never overflows float16 (65504)."""
        relu = self.net.add_activation(inp_f32, trt.ActivationType.RELU).get_output(0)
        return self.mul(relu, relu)


def _build_mrope_cos_sin(
    g: _Graph, position_ids: trt.ITensor, spec: RopeSpec
) -> tuple[trt.ITensor, trt.ITensor]:
    """Two-axis interleaved M-RoPE: [row0, col0, row1, col1, ...], duplicated across halves."""
    rot_dim = spec.rotary_dim
    quarter = rot_dim // 4
    exponents = np.arange(0, rot_dim, 2, dtype=np.float32) / np.float32(rot_dim)
    inv_freq = np.float32(1.0) / np.power(np.float32(spec.rope_theta), exponents, dtype=np.float32)
    inv_row = g.const_f32(inv_freq[0::2], shape=(1, quarter))
    inv_col = g.const_f32(inv_freq[1::2], shape=(1, quarter))

    pos_f32 = g.cast(position_ids, trt.float32)  # [2, L]
    seq_len_shape = g.net.add_shape(pos_f32).get_output(0)  # INT64 [2]
    len_1d = g.net.add_slice(seq_len_shape, start=(1,), shape=(1,), stride=(1,)).get_output(0)
    slice_2d_shape = g.net.add_concatenation([g.const_i64([1]), len_1d]).get_output(0)

    row_slice = g.net.add_slice(pos_f32, start=(0, 0), shape=(1, 1), stride=(1, 1))
    row_slice.set_input(2, slice_2d_shape)
    pos_row = g.reshape(row_slice.get_output(0), (-1, 1))  # [L, 1]

    col_slice = g.net.add_slice(pos_f32, start=(1, 0), shape=(1, 1), stride=(1, 1))
    col_slice.set_input(2, slice_2d_shape)
    pos_col = g.reshape(col_slice.get_output(0), (-1, 1))  # [L, 1]

    freq_row = g.reshape(g.mul(pos_row, inv_row), (-1, quarter, 1))  # [L, quarter, 1]
    freq_col = g.reshape(g.mul(pos_col, inv_col), (-1, quarter, 1))  # [L, quarter, 1]
    interleaved = g.net.add_concatenation([freq_row, freq_col])
    interleaved.axis = 2
    angles_half = g.reshape(interleaved.get_output(0), (-1, rot_dim // 2))  # [L, rot_dim // 2]

    dup = g.net.add_concatenation([angles_half, angles_half])
    dup.axis = 1
    angles = dup.get_output(0)  # [L, rot_dim]

    cos = g.reshape(
        g.net.add_unary(angles, trt.UnaryOperation.COS).get_output(0), (1, -1, rot_dim)
    )  # [1, L, rot_dim]
    sin = g.reshape(
        g.net.add_unary(angles, trt.UnaryOperation.SIN).get_output(0), (1, -1, rot_dim)
    )  # [1, L, rot_dim]
    return cos, sin


def _apply_rotary_f32(
    g: _Graph,
    states: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    num_heads: int,
    head_dim: int,
    rotary_dim: int,
) -> trt.ITensor:
    """Apply partial/full RoPE on states of shape [num_heads, L, head_dim] in FP32."""
    seq_dim = g.net.add_slice(
        g.net.add_shape(states).get_output(0), start=(1,), shape=(1,), stride=(1,)
    ).get_output(0)

    def slice_last(tensor: trt.ITensor, start_d: int, width_d: int) -> trt.ITensor:
        sl = g.net.add_slice(tensor, start=(0, 0, start_d), shape=(1, 1, 1), stride=(1, 1, 1))
        size_t = g.net.add_concatenation(
            [g.const_i64([num_heads]), seq_dim, g.const_i64([width_d])]
        ).get_output(0)
        sl.set_input(2, size_t)
        return sl.get_output(0)

    rot = slice_last(states, 0, rotary_dim)
    half = rotary_dim // 2
    x1 = slice_last(rot, 0, half)
    x2 = slice_last(rot, half, half)
    neg_x2 = g.net.add_unary(x2, trt.UnaryOperation.NEG).get_output(0)
    rot_half_cat = g.net.add_concatenation([neg_x2, x1])
    rot_half_cat.axis = 2
    rotated = g.add(g.mul(rot, cos), g.mul(rot_half_cat.get_output(0), sin))

    if rotary_dim == head_dim:
        return rotated
    passthrough = slice_last(states, rotary_dim, head_dim - rotary_dim)
    cat = g.net.add_concatenation([rotated, passthrough])
    cat.axis = 2
    return cat.get_output(0)


def _repeat_kv(
    g: _Graph, kv: trt.ITensor, num_kv_heads: int, kv_groups: int, head_dim: int
) -> trt.ITensor:
    """Expand [num_kv_heads, L, head_dim] -> [num_heads, L, head_dim]."""
    if kv_groups == 1:
        return kv
    expanded = g.reshape(kv, (num_kv_heads, 1, -1, head_dim))
    cat = g.net.add_concatenation([expanded] * kv_groups)
    cat.axis = 1
    return g.reshape(cat.get_output(0), (num_kv_heads * kv_groups, -1, head_dim))


def _build_allow_mask(
    g: _Graph, attention_mask: trt.ITensor, sliding_window: int | None
) -> trt.ITensor:
    """Boolean allow mask: [1, 1, L] for full_attention, [1, L, L] for sliding_attention."""
    zero_i32 = g.const_i32(0, shape=(1,))
    key_valid = g.ew(attention_mask, zero_i32, trt.ElementWiseOperation.GREATER)  # [L] bool
    key_mask_3d = g.reshape(key_valid, (1, 1, -1))  # [1, 1, L]
    if sliding_window is None:
        return key_mask_3d

    seq_shape = g.net.add_shape(attention_mask).get_output(0)  # INT64 [1]
    fill = g.net.add_fill((1,), trt.FillOperation.LINSPACE, trt.DataType.INT32)
    fill.set_input(0, seq_shape)
    fill.set_input(1, g.const_i32(0))  # 0-D scalar start required by TensorRT LINSPACE
    fill.set_input(2, g.const_i32([1]))  # 1-D delta matching rank 1
    idx = fill.get_output(0)  # [L] int32

    row_idx = g.reshape(idx, (-1, 1))  # [L, 1]
    col_idx = g.reshape(idx, (1, -1))  # [1, L]
    diff = g.sub(row_idx, col_idx)
    abs_diff = g.net.add_unary(diff, trt.UnaryOperation.ABS).get_output(0)
    win_const = g.const_i32(sliding_window, shape=(1, 1))
    not_exceed = g.net.add_unary(
        g.ew(abs_diff, win_const, trt.ElementWiseOperation.GREATER), trt.UnaryOperation.NOT
    ).get_output(0)  # [L, L] bool (|i - j| <= sliding_window)

    mask_3d_shape = g.net.add_concatenation(
        [g.const_i64([1]), seq_shape, seq_shape]
    ).get_output(0)
    in_window_3d = g.reshape_dynamic(not_exceed, mask_3d_shape)  # [1, L, L]
    return g.ew(in_window_3d, key_mask_3d, trt.ElementWiseOperation.AND)


def populate_neomme_network(
    network: trt.INetworkDefinition,
    cfg: NeoMMEModelConfig,
    weights: dict[str, np.ndarray],
    precision: str,
    quant_ctx: NeoMMEQuantContext | None = None,
) -> None:
    if precision not in _WEIGHT_DTYPES:
        raise ValueError(f"unsupported NeoMME precision {precision!r}")
    if quant_ctx is not None and precision != "bf16":
        raise ValueError(f"NeoMME FP8 builds in bf16 only, got precision {precision!r}")

    g = _Graph(network, precision, quant_ctx.keep_alive if quant_ctx is not None else None)
    fp32_wide = precision == "fp16"
    # fp16 keeps the projections in fp32 (fp16 range); bf16 has the fp32 exponent range, so
    # its projections run as bf16 GEMMs with fp32 accumulation.
    proj_f32 = precision != "bf16"

    input_ids = network.add_input("input_ids", trt.int32, (-1,))
    attention_mask = network.add_input("attention_mask", trt.int32, (-1,))
    position_ids = network.add_input("position_ids", trt.int32, (2, -1))
    is_patch = network.add_input("is_patch", trt.int32, (-1,))
    patch_index = network.add_input("patch_index", trt.int32, (-1,))
    pixel_values = network.add_input("pixel_values", trt.float32, (-1, cfg.patch_dim))
    selected_positions = (
        network.add_input("selected_positions", trt.int32, (-1,)) if cfg.has_mlm_head else None
    )

    # 1. Factorized token embeddings: [L] -> [L, embedding_rank] -> [L, hidden_size]
    word_table = g.const_weight(weights["embed_tokens.word_embeddings.weight"])
    word_gathered = g.cast(network.add_gather(word_table, input_ids, 0).get_output(0), trt.float32)
    text_embeds = g.linear_f32(
        word_gathered, weights["embed_tokens.embedding_projection.weight"], fp32_accum=fp32_wide
    )

    # 2. Patch stem: LayerNorm(3072, eps=1e-5) -> Linear -> GELU(erf) -> Linear(+bias)
    patch_norm = g.layer_norm_f32(
        pixel_values,
        weights["patch_embeddings.norm.weight"],
        weights["patch_embeddings.norm.bias"],
        1e-5,
    )
    patch_up = g.linear_f32(
        patch_norm, weights["patch_embeddings.up_proj.weight"], fp32_accum=fp32_wide
    )
    patch_act = g.gelu_erf_f32(patch_up)
    patch_feats = g.linear_f32(
        patch_act,
        weights["patch_embeddings.down_proj.weight"],
        weights["patch_embeddings.down_proj.bias"],
        fp32_accum=fp32_wide,
    )  # [P, hidden_size]

    gathered_patches = network.add_gather(patch_feats, patch_index, 0).get_output(0)  # [L, H]
    is_patch_bool = g.reshape(
        g.ew(is_patch, g.const_i32(0, shape=(1,)), trt.ElementWiseOperation.GREATER), (-1, 1)
    )
    hidden = network.add_select(is_patch_bool, gathered_patches, text_embeds).get_output(0)

    # 3. Initial embedding RMSNorm (reused across all layers via lambdas)
    hidden = g.rms_norm_f32(hidden, cfg.norm_eps)
    initial_hidden = hidden

    # 4. Value embeddings table gathered once for value_embedding_layers
    val_table = g.const_weight(weights["value_embeddings.weight"])
    val_embeds_raw = g.cast(
        network.add_gather(val_table, input_ids, 0).get_output(0), trt.float32
    )  # [L, kv_width]
    val_embeds_heads = g.reshape(
        val_embeds_raw, (-1, cfg.num_key_value_heads, cfg.head_dim), second_transpose=(1, 0, 2)
    )  # [num_kv_heads, L, head_dim]

    # 5. Precompute per-layer-type M-RoPE cos/sin and unique allow masks
    rope_cache: dict[str, tuple[trt.ITensor, trt.ITensor]] = {
        ltype: _build_mrope_cos_sin(g, position_ids, spec)
        for ltype, spec in cfg.rope_specs.items()
    }
    mask_cache: dict[int | None, trt.ITensor] = {}
    for win in set(cfg.sliding_windows):
        mask_cache[win] = _build_allow_mask(g, attention_mask, win)

    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    kv_groups = num_heads // num_kv_heads
    head_dim = cfg.head_dim
    q_width = num_heads * head_dim
    q_scale = g.const_f32(head_dim**-0.5, shape=(1, 1, 1))
    res_mult = g.const_f32(cfg.residual_multiplier, shape=(1, 1))
    eps_norm_12 = g.const_f32(1e-12, shape=(1, 1, 1))
    val_layer_set = set(cfg.value_embedding_layers)

    for layer_idx in range(cfg.num_hidden_layers):
        p = f"layers.{layer_idx}."
        ltype = cfg.layer_types[layer_idx]
        win = cfg.sliding_windows[layer_idx]
        lambdas = weights[f"{p}lambdas"]

        l0 = g.const_f32(float(lambdas[0]), shape=(1, 1))
        l1 = g.const_f32(float(lambdas[1]), shape=(1, 1))
        mixed = g.add(g.mul(l0, hidden), g.mul(l1, initial_hidden))
        normed = g.rms_norm_f32(mixed, cfg.norm_eps)

        q = g.linear_f32(
            normed,
            weights[f"{p}self_attn.q_proj.weight"],
            weights.get(f"{p}self_attn.q_proj.bias"),
            fp32_accum=proj_f32,
        )
        k = g.linear_f32(
            normed,
            weights[f"{p}self_attn.k_proj.weight"],
            weights.get(f"{p}self_attn.k_proj.bias"),
            fp32_accum=proj_f32,
        )
        v = g.linear_f32(
            normed,
            weights[f"{p}self_attn.v_proj.weight"],
            weights.get(f"{p}self_attn.v_proj.bias"),
            fp32_accum=proj_f32,
        )

        q_heads = g.reshape(q, (-1, num_heads, head_dim), second_transpose=(1, 0, 2))
        k_heads = g.reshape(k, (-1, num_kv_heads, head_dim), second_transpose=(1, 0, 2))
        v_heads = g.reshape(v, (-1, num_kv_heads, head_dim), second_transpose=(1, 0, 2))

        q_heads = g.rms_norm_f32(q_heads, cfg.norm_eps)
        k_heads = g.rms_norm_f32(k_heads, cfg.norm_eps)

        cos, sin = rope_cache[ltype]
        rot_dim = cfg.rope_specs[ltype].rotary_dim
        q_heads = _apply_rotary_f32(g, q_heads, cos, sin, num_heads, head_dim, rot_dim)
        k_heads = _apply_rotary_f32(g, k_heads, cos, sin, num_kv_heads, head_dim, rot_dim)

        if layer_idx in val_layer_set:
            v_heads = g.add(v_heads, val_embeds_heads)

        k_rep = _repeat_kv(g, k_heads, num_kv_heads, kv_groups, head_dim)
        v_rep = _repeat_kv(g, v_heads, num_kv_heads, kv_groups, head_dim)

        # Pre-scale Q in FP32 before Q @ K^T to eliminate score overflow for large norms/dims.
        q_scaled = g.mul(q_heads, q_scale)
        scores = network.add_matrix_multiply(
            q_scaled, trt.MatrixOperation.NONE, k_rep, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)  # [num_heads, L, L] FP32

        allow = mask_cache[win]
        masked_scores = network.add_select(
            allow, scores, g.const_f32(_FLOAT32_MIN, shape=(1, 1, 1))
        ).get_output(0)
        softmax = network.add_softmax(masked_scores)
        softmax.axes = 1 << 2
        probs = softmax.get_output(0)

        attn_out = network.add_matrix_multiply(
            probs, trt.MatrixOperation.NONE, v_rep, trt.MatrixOperation.NONE
        ).get_output(0)  # [num_heads, L, head_dim]

        # Exclusive self-attention in FP32 with max-|V| scaling (safe for both V=0 and |V|>1.84e19).
        v_abs = network.add_unary(v_rep, trt.UnaryOperation.ABS).get_output(0)
        v_max = network.add_reduce(v_abs, trt.ReduceOperation.MAX, 1 << 2, True).get_output(0)
        v_scale = g.ew(v_max, g.const_f32(1.0, shape=(1, 1, 1)), trt.ElementWiseOperation.MAX)
        v_scaled = g.div(v_rep, v_scale)
        v_sq_sum = network.add_reduce(
            g.mul(v_scaled, v_scaled), trt.ReduceOperation.SUM, 1 << 2, True
        ).get_output(0)
        v_norm = g.ew(
            network.add_unary(v_sq_sum, trt.UnaryOperation.SQRT).get_output(0),
            g.div(eps_norm_12, v_scale),
            trt.ElementWiseOperation.MAX,
        )
        v_unit = g.div(v_scaled, v_norm)
        attn_abs = network.add_unary(attn_out, trt.UnaryOperation.ABS).get_output(0)
        attn_scale = g.ew(
            network.add_reduce(attn_abs, trt.ReduceOperation.MAX, 1 << 2, True).get_output(0),
            g.const_f32(1.0, shape=(1, 1, 1)),
            trt.ElementWiseOperation.MAX,
        )
        attn_scaled = g.div(attn_out, attn_scale)
        proj_coeff = network.add_reduce(
            g.mul(attn_scaled, v_unit), trt.ReduceOperation.SUM, 1 << 2, True
        ).get_output(0)
        alpha = weights[f"{p}self_attn.exclusive_self_attention.alpha"]
        alpha_tanh = g.const_f32(
            np.tanh(alpha.astype(np.float64)).astype(np.float32), shape=(num_heads, 1, 1)
        )
        corr_scaled = g.mul(g.mul(alpha_tanh, proj_coeff), v_unit)

        # Keep direct attention unscaled (preserving small channels like 2^-30 alongside 2^126 when
        # alpha == 0), and apply gate before restoring attn_scale on the exclusivity correction.
        attn_lh = g.reshape(attn_out, (num_heads, -1, head_dim), second_transpose=(1, 0, 2))
        corr_scaled_lh = g.reshape(
            corr_scaled, (num_heads, -1, head_dim), second_transpose=(1, 0, 2)
        )
        attn_scale_lh = g.reshape(
            attn_scale, (num_heads, -1, 1), second_transpose=(1, 0, 2)
        )
        gate_logits = g.linear_f32(
            normed,
            weights[f"{p}self_attn.output_projection.gate_proj.weight"],
            fp32_accum=fp32_wide,
        )
        gate = network.add_activation(gate_logits, trt.ActivationType.SIGMOID).get_output(0)
        gate_lh = g.reshape(gate, (-1, num_heads, head_dim))
        gated_lh = g.sub(
            g.mul(attn_lh, gate_lh),
            g.mul(corr_scaled_lh, g.mul(gate_lh, attn_scale_lh)),
        )
        o_out = g.linear_f32(
            g.reshape(gated_lh, (-1, q_width)),
            weights[f"{p}self_attn.output_projection.o_proj.weight"],
            weights.get(f"{p}self_attn.output_projection.o_proj.bias"),
            fp32_accum=proj_f32,
        )
        hidden = g.add(hidden, g.mul(res_mult, o_out))

        # MLP with power-of-two column exponent balancing + 4 disjoint ReLU2 buckets:
        # Quantize down_proj to target precision first, then factor w_q[:, j] = w_bal[:, j] * 2^(2*k_j)
        # (bit-exact power-of-two exponent shift!) and fold 2^k_j into relu[:, j] so w_bal has O(1)
        # column norm and neither (relu/S_b)^2 nor its product with w_bal can overflow or underflow.
        post_norm = g.rms_norm_f32(hidden, cfg.norm_eps)
        up = g.linear_f32(
            post_norm,
            weights[f"{p}mlp.up_proj.weight"],
            weights.get(f"{p}mlp.up_proj.bias"),
            fp32_accum=proj_f32,
        )
        if precision == "bf16":
            # relu2 in fp32 (no overflow in the bf16 exponent range), then one bf16 GEMM (FP8
            # when quantized); the exponent buckets below only guard the fp16 range and exact fp32.
            relu2 = g.relu2_f32(up)
            down_fp8 = quant_ctx.get(f"{p}mlp.down_proj") if quant_ctx is not None else None
            if down_fp8 is not None:
                down = g.linear_fp8(relu2, down_fp8, weights.get(f"{p}mlp.down_proj.bias"))
            else:
                down = g.linear_f32(
                    relu2,
                    weights[f"{p}mlp.down_proj.weight"],
                    weights.get(f"{p}mlp.down_proj.bias"),
                )
            hidden = g.add(hidden, g.mul(res_mult, down))
            continue
        relu_raw = network.add_activation(up, trt.ActivationType.RELU).get_output(0)

        # Elementwise dyadic exponent partitioning on BOTH down_proj weights and ReLU activations:
        # every nonzero scaled weight lies in [2^-32, 2^32] and every nonzero squared scaled ReLU
        # lies in (2^-32, 2^32], so every matmul term lies in (2^-64, 2^64] with zero cross-entry
        # or cross-column underflow/overflow before _scale_mlp_bucket_residual restores exponents.
        w_down_q = _quantize_weight_to_precision(weights[f"{p}mlp.down_proj.weight"], precision)
        abs_w = np.abs(w_down_q)
        w_bands = (
            ((abs_w > 0.0) & (abs_w <= float(2.0**-80)), -96),
            ((abs_w > float(2.0**-80)) & (abs_w <= float(2.0**-32)), -48),
            ((abs_w > float(2.0**-32)) & (abs_w <= float(2.0**32)), 0),
            ((abs_w > float(2.0**32)) & (abs_w <= float(2.0**80)), 48),
            (abs_w > float(2.0**80), 96),
        )
        w_groups: list[tuple[trt.ITensor, int]] = []
        for mask, w_exp in w_bands:
            if np.any(mask) or (w_exp == 0 and not w_groups):
                w_part = np.ascontiguousarray(
                    np.ldexp(np.where(mask, w_down_q, 0.0), -w_exp), dtype=np.float32
                )
                w_groups.append((g.const_f32(w_part, shape=w_part.shape), w_exp))

        zero_2d = g.const_f32(0.0, shape=(1, 1))
        act_cuts = (-80, -48, -16, 16, 48, 80)
        act_s_exps = (-96, -64, -32, 0, 32, 64, 112)
        gt_flags = [
            g.ew(relu_raw, g.const_f32(float(2.0**cut), shape=(1, 1)), trt.ElementWiseOperation.GREATER)
            for cut in act_cuts
        ]
        scaled_buckets: list[tuple[trt.ITensor, int]] = []
        for idx, s_exp in enumerate(act_s_exps):
            if idx == 0:
                in_band = network.add_unary(gt_flags[0], trt.UnaryOperation.NOT).get_output(0)
            elif idx == len(act_cuts):
                in_band = gt_flags[-1]
            else:
                not_upper = network.add_unary(gt_flags[idx], trt.UnaryOperation.NOT).get_output(0)
                in_band = g.ew(gt_flags[idx - 1], not_upper, trt.ElementWiseOperation.AND)
            r_band = network.add_select(in_band, relu_raw, zero_2d).get_output(0)
            if s_exp == 0:
                r_scaled = r_band
            elif s_exp < 0:
                # 2^(-s_exp) <= 2^96 fits normal FP32 with wide margin (never Inf -> no 0 * Inf NaN).
                r_scaled = g.mul(r_band, g.const_f32(float(2.0 ** (-s_exp)), shape=(1, 1)))
            else:
                r_scaled = g.div(r_band, g.const_f32(float(2.0**s_exp), shape=(1, 1)))
            scaled_buckets.append((g.mul(r_scaled, r_scaled), s_exp))

        down_res: trt.ITensor | None = None
        for sq_act, s_exp in scaled_buckets:
            for w_const, w_exp in w_groups:
                part = network.add_matrix_multiply(
                    sq_act, trt.MatrixOperation.NONE, w_const, trt.MatrixOperation.TRANSPOSE
                ).get_output(0)
                term = _scale_mlp_bucket_residual(
                    g, part, float(cfg.residual_multiplier), s_exp, w_exp
                )
                down_res = term if down_res is None else g.add(down_res, term)
        assert down_res is not None
        down_bias = weights.get(f"{p}mlp.down_proj.bias")
        if down_bias is not None:
            down_res = g.add(
                down_res, g.mul(res_mult, g.const_f32(down_bias, shape=(1, cfg.hidden_size)))
            )
        hidden = g.add(hidden, down_res)

    final_hidden = g.rms_norm_f32(hidden, cfg.norm_eps)
    final_hidden.name = "last_hidden_state"
    network.mark_output(final_hidden)

    if cfg.has_mlm_head and selected_positions is not None:
        selected_hidden = network.add_gather(final_hidden, selected_positions, 0).get_output(0)
        unembed_T = np.ascontiguousarray(weights["unembedding_projection.weight"].T)
        rank_hidden = g.linear_f32(selected_hidden, unembed_T, fp32_accum=True)
        logits = g.linear_f32(rank_hidden, weights["lm_head.weight"], fp32_accum=True)
        logits.name = "logits"
        network.mark_output(logits)


def serialize_neomme_engine(
    cfg: NeoMMEModelConfig,
    weights: dict[str, np.ndarray],
    *,
    precision: str,
    max_sequence_length: int,
    max_patches: int,
    verbose: bool = False,
    quant_ctx: NeoMMEQuantContext | None = None,
) -> bytes:
    _TRT_LOGGER.min_severity = trt.Logger.VERBOSE if verbose else trt.Logger.WARNING
    builder = trt.Builder(_TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    populate_neomme_network(network, cfg, weights, precision, quant_ctx)

    opt_seq = min(max_sequence_length, max(16, max_sequence_length // 4))
    opt_patches = min(max_patches, max(4, max_patches // 4))
    opt_sel = min(max_sequence_length, 16)

    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1,), (opt_seq,), (max_sequence_length,))
    profile.set_shape("attention_mask", (1,), (opt_seq,), (max_sequence_length,))
    profile.set_shape("position_ids", (2, 1), (2, opt_seq), (2, max_sequence_length))
    profile.set_shape("is_patch", (1,), (opt_seq,), (max_sequence_length,))
    profile.set_shape("patch_index", (1,), (opt_seq,), (max_sequence_length,))
    profile.set_shape(
        "pixel_values",
        (1, cfg.patch_dim),
        (opt_patches, cfg.patch_dim),
        (max_patches, cfg.patch_dim),
    )
    if cfg.has_mlm_head:
        profile.set_shape("selected_positions", (1,), (opt_sel,), (max_sequence_length,))

    bcfg = builder.create_builder_config()
    if bcfg is None:
        raise RuntimeError("TensorRT failed to create BuilderConfig")
    bcfg.builder_optimization_level = 3
    bcfg.clear_flag(trt.BuilderFlag.TF32)
    bcfg.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, bcfg)
    if serialized is None:
        raise RuntimeError("TensorRT failed to serialize NeoMME engine")
    return bytes(serialized)
