# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly-typed TensorRT graph primitives for Inkling 2 Loop."""

from __future__ import annotations

import math
from typing import Any

import ml_dtypes
import numpy as np
import tensorrt as trt

BF16 = np.dtype(ml_dtypes.bfloat16)
FP8_E4M3 = np.dtype(ml_dtypes.float8_e4m3fn)

_TRT_TO_NP: dict[trt.DataType, np.dtype] = {
    trt.float32: np.dtype(np.float32),
    trt.bfloat16: BF16,
    trt.int32: np.dtype(np.int32),
    trt.int64: np.dtype(np.int64),
    trt.int8: np.dtype(np.int8),
    trt.fp8: FP8_E4M3,
}


class TrtGraph:
    """Thin strongly-typed TensorRT network builder keeping numpy constant buffers alive."""

    def __init__(self, network: trt.INetworkDefinition) -> None:
        self.n = network
        self._keep: list[np.ndarray] = []

    def input(self, name: str, dtype: trt.DataType, shape: tuple[int, ...]) -> trt.ITensor:
        return self.n.add_input(name, dtype, shape)

    def output(self, tensor: trt.ITensor, name: str) -> None:
        tensor.name = name
        self.n.mark_output(tensor)

    def const(self, arr: np.ndarray) -> trt.ITensor:
        buf = np.ascontiguousarray(arr)
        self._keep.append(buf)
        if buf.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, buf.ctypes.data, buf.size)
        elif buf.dtype == FP8_E4M3:
            weights = trt.Weights(trt.fp8, buf.ctypes.data, buf.size)
        else:
            weights = trt.Weights(buf)
        return self.n.add_constant(tuple(buf.shape), weights).get_output(0)

    def scalar(self, value: float | int, dtype: trt.DataType, rank: int = 1) -> trt.ITensor:
        np_dt = _TRT_TO_NP[dtype]
        shape = (1,) * rank
        return self.const(np.full(shape, value, dtype=np_dt))

    def cast(self, x: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def elt(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.n.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.DIV)

    def maximum(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.MAX)

    def minimum(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.MIN)

    def unary(self, x: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.n.add_unary(x, op).get_output(0)

    def sigmoid(self, x: trt.ITensor) -> trt.ITensor:
        return self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)

    def tanh(self, x: trt.ITensor) -> trt.ITensor:
        return self.n.add_activation(x, trt.ActivationType.TANH).get_output(0)

    def gelu_erf(self, x: trt.ITensor, *, out_dtype: trt.DataType | None = None) -> trt.ITensor:
        """Exact erf-based GELU evaluated in FP32."""
        target = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        rank = len(x.shape)
        half = self.scalar(0.5, trt.float32, rank)
        one = self.scalar(1.0, trt.float32, rank)
        inv_sqrt2 = self.scalar(1.0 / math.sqrt(2.0), trt.float32, rank)
        erf_val = self.unary(self.mul(xf, inv_sqrt2), trt.UnaryOperation.ERF)
        out = self.mul(self.mul(xf, half), self.add(one, erf_val))
        return self.cast(out, target)

    def reshape(self, x: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        sh = self.n.add_shuffle(x)
        sh.reshape_dims = dims
        return sh.get_output(0)

    def unsqueeze0(self, x: trt.ITensor) -> trt.ITensor:
        """Prepend a leading size-1 axis to a tensor with arbitrary dynamic dimensions."""
        in_shape = self.n.add_shape(x).get_output(0)
        new_shape = self.concat([self.const(np.array([1], dtype=np.int64)), in_shape], axis=0)
        sh = self.n.add_shuffle(x)
        sh.set_input(1, new_shape)
        return sh.get_output(0)

    def permute(self, x: trt.ITensor, order: tuple[int, ...]) -> trt.ITensor:
        sh = self.n.add_shuffle(x)
        sh.first_transpose = order
        return sh.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        norm_axis = axis if axis >= 0 else len(tensors[0].shape) + axis
        layer = self.n.add_concatenation(tensors)
        layer.axis = norm_axis
        return layer.get_output(0)

    def gather(self, data: trt.ITensor, indices: trt.ITensor, axis: int) -> trt.ITensor:
        norm_axis = axis if axis >= 0 else len(data.shape) + axis
        return self.n.add_gather(data, indices, norm_axis).get_output(0)

    def gather_elements(self, data: trt.ITensor, indices: trt.ITensor, axis: int) -> trt.ITensor:
        norm_axis = axis if axis >= 0 else len(data.shape) + axis
        layer = self.n.add_gather_v2(data, indices, trt.GatherMode.ELEMENT)
        layer.axis = norm_axis
        return layer.get_output(0)

    def softmax(self, x: trt.ITensor, axis: int) -> trt.ITensor:
        norm_axis = axis if axis >= 0 else len(x.shape) + axis
        layer = self.n.add_softmax(x)
        layer.axes = 1 << norm_axis
        return layer.get_output(0)

    def reduce(
        self,
        x: trt.ITensor,
        op: trt.ReduceOperation,
        axis: int,
        *,
        keep_dims: bool = True,
    ) -> trt.ITensor:
        norm_axis = axis if axis >= 0 else len(x.shape) + axis
        return self.n.add_reduce(x, op, 1 << norm_axis, keep_dims).get_output(0)

    def matmul(
        self,
        a: trt.ITensor,
        b: trt.ITensor,
        *,
        op_a: trt.MatrixOperation = trt.MatrixOperation.NONE,
        op_b: trt.MatrixOperation = trt.MatrixOperation.NONE,
    ) -> trt.ITensor:
        return self.n.add_matrix_multiply(a, op_a, b, op_b).get_output(0)

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray | trt.ITensor,
        bias: np.ndarray | None = None,
        *,
        out_dtype: trt.DataType | None = None,
        fp32_accum: bool = True,
    ) -> trt.ITensor:
        """Compute x @ weight^T (+ bias), keeping BF16 constants compact on Tensor Cores."""
        target = x.dtype if out_dtype is None else out_dtype
        w_const = self.const(weight) if isinstance(weight, np.ndarray) else weight
        use_bf16_tc = (
            bias is None
            and not fp32_accum
            and x.dtype == trt.bfloat16
            and w_const.dtype == trt.bfloat16
            and target == trt.bfloat16
        )
        if use_bf16_tc:
            y = self.matmul(x, w_const, op_b=trt.MatrixOperation.TRANSPOSE)
            return self.cast(y, target)

        lhs = self.cast(x, trt.float32) if fp32_accum else x
        w_tensor = self.cast(w_const, trt.float32) if fp32_accum else w_const
        if not fp32_accum and w_tensor.dtype != lhs.dtype:
            w_tensor = self.cast(w_tensor, lhs.dtype)
        y = self.matmul(lhs, w_tensor, op_b=trt.MatrixOperation.TRANSPOSE)
        if bias is not None:
            b_arr = bias.astype(np.float32) if fp32_accum else bias
            b_shape = (1,) * (len(y.shape) - 1) + (int(b_arr.shape[-1]),)
            b_tensor = self.const(b_arr.reshape(b_shape))
            if b_tensor.dtype != y.dtype:
                b_tensor = self.cast(b_tensor, y.dtype)
            y = self.add(y, b_tensor)
        return self.cast(y, target)

    def dim0_i64(self, x: trt.ITensor) -> trt.ITensor:
        """Return 1-element int64 shape tensor holding dim 0 of x."""
        sh = self.n.add_shape(x).get_output(0)
        return self.gather(sh, self.const(np.array([0], dtype=np.int32)), 0)

    def rms_norm_unweighted(
        self,
        x: trt.ITensor,
        eps: float,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Overflow- and underflow-safe unweighted RMSNorm evaluated in FP32."""
        target = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        rank = len(x.shape)
        max_abs = self.reduce(
            self.unary(xf, trt.UnaryOperation.ABS),
            trt.ReduceOperation.MAX,
            -1,
            keep_dims=True,
        )
        one = self.scalar(1.0, trt.float32, rank)
        scale = self.maximum(max_abs, one)
        xs = self.div(xf, scale)
        inv_scale = self.div(one, scale)
        eps_scaled = self.mul(self.scalar(eps, trt.float32, rank), self.mul(inv_scale, inv_scale))
        mean_sq = self.reduce(self.mul(xs, xs), trt.ReduceOperation.AVG, -1, keep_dims=True)
        rms = self.unary(self.add(mean_sq, eps_scaled), trt.UnaryOperation.SQRT)
        out = self.div(xs, rms)
        return self.cast(out, target)

    def rms_norm(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        eps: float,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Weighted RMSNorm matching Inkling2LoopRMSNorm: `(weight * normed).to(out_dtype)`."""
        target = x.dtype if out_dtype is None else out_dtype
        normed = self.rms_norm_unweighted(x, eps, out_dtype=trt.float32)
        w_shape = (1,) * (len(x.shape) - 1) + (int(weight.shape[-1]),)
        w = self.const(weight.astype(np.float32).reshape(w_shape))
        return self.cast(self.mul(normed, w), target)

    def layer_norm(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Overflow- and underflow-safe FP32 LayerNorm."""
        target = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        rank = len(x.shape)
        max_abs = self.reduce(
            self.unary(xf, trt.UnaryOperation.ABS),
            trt.ReduceOperation.MAX,
            -1,
            keep_dims=True,
        )
        one = self.scalar(1.0, trt.float32, rank)
        scale = self.maximum(max_abs, one)
        xs = self.div(xf, scale)
        mean_s = self.reduce(xs, trt.ReduceOperation.AVG, -1, keep_dims=True)
        cs = self.sub(xs, mean_s)
        inv_scale = self.div(one, scale)
        eps_scaled = self.mul(self.mul(self.scalar(eps, trt.float32, rank), inv_scale), inv_scale)
        var = self.reduce(self.mul(cs, cs), trt.ReduceOperation.AVG, -1, keep_dims=True)
        std = self.unary(self.add(var, eps_scaled), trt.UnaryOperation.SQRT)
        is_zero = self.elt(std, self.scalar(0.0, trt.float32, rank), trt.ElementWiseOperation.EQUAL)
        safe_std = self.n.add_select(is_zero, one, std).get_output(0)
        normed = self.div(cs, safe_std)
        w_shape = (1,) * (rank - 1) + (int(weight.shape[-1]),)
        out = self.add(
            self.mul(normed, self.const(weight.astype(np.float32).reshape(w_shape))),
            self.const(bias.astype(np.float32).reshape(w_shape)),
        )
        return self.cast(out, target)

    def l2_clip(
        self,
        x: trt.ITensor,
        threshold: float,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Overflow-safe per-vector L2 norm clip matching Inkling2LoopL2Clip."""
        target = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        rank = len(x.shape)
        max_abs = self.reduce(
            self.unary(xf, trt.UnaryOperation.ABS),
            trt.ReduceOperation.MAX,
            -1,
            keep_dims=True,
        )
        one = self.scalar(1.0, trt.float32, rank)
        scale = self.maximum(max_abs, one)
        xs = self.div(xf, scale)
        norm_scaled = self.unary(
            self.reduce(self.mul(xs, xs), trt.ReduceOperation.SUM, -1, keep_dims=True),
            trt.UnaryOperation.SQRT,
        )
        eps_scaled = self.div(self.scalar(1.0e-6, trt.float32, rank), scale)
        clipped_scale = self.minimum(
            self.div(self.scalar(threshold, trt.float32, rank), self.add(norm_scaled, eps_scaled)),
            scale,
        )
        return self.cast(self.mul(xs, clipped_scale), target)

    def scaled_l2_clip(
        self,
        x: trt.ITensor,
        scale: np.ndarray,
        threshold: float,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Learned per-(head, dim) scale followed by L2 clip."""
        target = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        s_shape = (1,) * (len(x.shape) - scale.ndim) + tuple(scale.shape)
        scaled = self.mul(xf, self.const(scale.astype(np.float32).reshape(s_shape)))
        return self.l2_clip(scaled, threshold, out_dtype=target)

    def log_scale(
        self,
        x: trt.ITensor,
        position_ids: trt.ITensor,
        alpha: float,
        n_floor: int,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Position log scaling `1 + alpha * log(max((pos + 1) / n_floor, 1))`."""
        target = x.dtype if out_dtype is None else out_dtype
        pos_f = self.cast(position_ids, trt.float32)
        ratio = self.div(
            self.add(pos_f, self.scalar(1.0, trt.float32, 1)),
            self.scalar(float(n_floor), trt.float32, 1),
        )
        clamped = self.maximum(ratio, self.scalar(1.0, trt.float32, 1))
        tau = self.add(
            self.scalar(1.0, trt.float32, 1),
            self.mul(
                self.scalar(alpha, trt.float32, 1), self.unary(clamped, trt.UnaryOperation.LOG)
            ),
        )
        tau_bcast = self.reshape(tau, (-1,) + (1,) * (len(x.shape) - 1))
        return self.cast(self.mul(self.cast(x, trt.float32), tau_bcast), target)

    def log_scaled_l2_clip(
        self,
        x: trt.ITensor,
        scale: np.ndarray,
        threshold: float,
        position_ids: trt.ITensor,
        alpha: float,
        n_floor: int,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Exact match to Inkling2LoopLogScaledL2Clip including intermediate dtype rounding."""
        target = x.dtype if out_dtype is None else out_dtype
        clipped = self.scaled_l2_clip(x, scale, threshold, out_dtype=target)
        return self.log_scale(clipped, position_ids, alpha, n_floor, out_dtype=target)

    def softcap(self, x_fp32: trt.ITensor, cap: float) -> trt.ITensor:
        rank = len(x_fp32.shape)
        c = self.scalar(cap, trt.float32, rank)
        return self.mul(self.tanh(self.div(x_fp32, c)), c)

    def static_sconv(
        self,
        x: trt.ITensor,
        state: trt.ITensor,
        weight_c_k: np.ndarray,
        kernel_size: int,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> tuple[trt.ITensor, trt.ITensor]:
        """Causal depthwise short convolution `(conv(x) + x) / sqrt(K + 1)` in FP32.

        Args:
            x: `(T, C)` input tensor.
            state: `(K-1, C)` FP32 left-context state.
            weight_c_k: `(C, K)` weights where `[:, 0]` weights the oldest tap and `[:, K-1]` the current token.
        """
        target = x.dtype if out_dtype is None else out_dtype
        channels = int(x.shape[1])
        xf = self.cast(x, trt.float32)
        sf = self.cast(state, trt.float32)
        full = self.concat([sf, xf], axis=0)  # (K - 1 + T, C)
        t_dim = self.dim0_i64(x)
        size_tc = self.concat([t_dim, self.const(np.array([channels], dtype=np.int64))], axis=0)

        w_fp32 = weight_c_k.astype(np.float32)
        acc: trt.ITensor | None = None
        for k in range(kernel_size):
            sl = self.n.add_slice(full, (k, 0), (1, channels), (1, 1))
            sl.set_input(2, size_tc)
            tap = sl.get_output(0)
            term = self.mul(tap, self.const(w_fp32[:, k].reshape(1, channels)))
            acc = term if acc is None else self.add(acc, term)
        assert acc is not None
        out = self.mul(
            self.add(acc, xf),
            self.scalar(1.0 / math.sqrt(float(kernel_size + 1)), trt.float32, 2),
        )

        start_state = self.concat([t_dim, self.const(np.array([0], dtype=np.int64))], axis=0)
        sl_state = self.n.add_slice(full, (0, 0), (kernel_size - 1, channels), (1, 1))
        sl_state.set_input(1, start_state)
        new_state = sl_state.get_output(0)
        return self.cast(out, target), new_state

    def dynamic_sconv(
        self,
        x: trt.ITensor,
        dynamic_input: trt.ITensor,
        state: trt.ITensor,
        static_w_k_c: np.ndarray,
        weight_proj_hk_in: np.ndarray,
        num_heads: int,
        kernel_size: int,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> tuple[trt.ITensor, trt.ITensor]:
        """Dynamic causal short convolution matching Inkling2LoopDynamicShortConvolution."""
        target = x.dtype if out_dtype is None else out_dtype
        channels = int(x.shape[1])
        head_dim = channels // num_heads

        # Dynamic weights: linear in BF16 (FP32 accum) -> cast FP32 to match HF linear output rounding.
        dyn_raw = self.linear(
            dynamic_input, weight_proj_hk_in, out_dtype=trt.bfloat16, fp32_accum=True
        )
        dyn_fp32 = self.reshape(self.cast(dyn_raw, trt.float32), (-1, num_heads, 1, kernel_size))
        stat_fp32 = self.const(
            static_w_k_c.astype(np.float32).T.reshape(1, num_heads, head_dim, kernel_size)
        )
        # weights: (T, num_heads, head_dim, K) -> (T, C, K), where lag=0 weights the current token.
        weights = self.reshape(self.add(stat_fp32, dyn_fp32), (-1, channels, kernel_size))

        xf = self.cast(x, trt.float32)
        sf = self.cast(state, trt.float32)
        full = self.concat([sf, xf], axis=0)  # (K - 1 + T, C)
        t_dim = self.dim0_i64(x)
        size_tc = self.concat([t_dim, self.const(np.array([channels], dtype=np.int64))], axis=0)
        size_tc1 = self.concat([t_dim, self.const(np.array([channels, 1], dtype=np.int64))], axis=0)

        acc: trt.ITensor | None = None
        for lag in range(kernel_size):
            # lag=0 corresponds to start = K - 1 (current token); lag=K-1 to start = 0.
            sl_x = self.n.add_slice(full, (kernel_size - 1 - lag, 0), (1, channels), (1, 1))
            sl_x.set_input(2, size_tc)
            tap = sl_x.get_output(0)

            sl_w = self.n.add_slice(weights, (0, 0, lag), (1, channels, 1), (1, 1, 1))
            sl_w.set_input(2, size_tc1)
            w_lag = self.reshape(sl_w.get_output(0), (-1, channels))

            term = self.mul(tap, w_lag)
            acc = term if acc is None else self.add(acc, term)
        assert acc is not None
        out = self.mul(
            self.add(acc, xf),
            self.scalar(1.0 / math.sqrt(float(2 * kernel_size + 1)), trt.float32, 2),
        )

        start_state = self.concat([t_dim, self.const(np.array([0], dtype=np.int64))], axis=0)
        sl_state = self.n.add_slice(full, (0, 0), (kernel_size - 1, channels), (1, 1))
        sl_state.set_input(1, start_state)
        new_state = sl_state.get_output(0)
        return self.cast(out, target), new_state

    def block_attn_res(
        self,
        block_states: trt.ITensor | None,
        partial_state: trt.ITensor,
        query_fp32: np.ndarray,
        eps: float = 1.0e-6,
    ) -> trt.ITensor:
        """Attention residual over `[block_states, partial_state]` returning `(T, Q, H)` FP32."""
        hidden = int(partial_state.shape[-1])
        part_3d = self.reshape(self.cast(partial_state, trt.float32), (-1, 1, hidden))
        if block_states is None:
            stacked = part_3d
        else:
            stacked = self.concat([self.cast(block_states, trt.float32), part_3d], axis=1)
        normed = self.rms_norm_unweighted(stacked, eps, out_dtype=trt.float32)  # (T, B+1, H)
        q_2d = query_fp32.astype(np.float32).reshape(-1, hidden)
        num_q = int(q_2d.shape[0])
        q = self.const(q_2d.reshape(1, num_q, hidden))
        scores = self.mul(
            self.matmul(q, normed, op_b=trt.MatrixOperation.TRANSPOSE),
            self.scalar(1.0 / math.sqrt(float(hidden)), trt.float32, 3),
        )  # (T, Q, B+1)
        probs = self.softmax(scores, axis=2)
        return self.matmul(probs, normed)  # (T, Q, H) FP32

    def message_gate(
        self,
        h_fp32: trt.ITensor,
        msg_fp32: trt.ITensor,
        down_w_bf16: np.ndarray,
        forget_w_fp32: np.ndarray,
        gain_w_fp32: np.ndarray,
        eps: float,
    ) -> trt.ITensor:
        """Mixes hidden state and cross-pass message in FP32 matching Inkling2LoopMessageGate."""
        h_norm = self.rms_norm_unweighted(h_fp32, eps, out_dtype=trt.float32)
        m_norm = self.rms_norm_unweighted(msg_fp32, eps, out_dtype=trt.float32)
        cat_bf16 = self.cast(self.concat([h_norm, m_norm], axis=-1), trt.bfloat16)
        low_rank = self.cast(
            self.linear(cat_bf16, down_w_bf16, out_dtype=trt.bfloat16, fp32_accum=True),
            trt.float32,
        )
        forget = self.tanh(
            self.linear(low_rank, forget_w_fp32, out_dtype=trt.float32, fp32_accum=True)
        )
        gain = self.tanh(self.linear(low_rank, gain_w_fp32, out_dtype=trt.float32, fp32_accum=True))
        one = self.scalar(1.0, trt.float32, len(h_fp32.shape))
        return self.add(self.mul(self.sub(one, forget), h_fp32), self.mul(gain, msg_fp32))


def build_engine(
    build_fn: Any,
    profiles: list[dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]],
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Compile a strongly-typed TensorRT engine with one or more optimization profiles."""
    severity = trt.Logger.INFO if verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = TrtGraph(network)
    build_fn(graph)

    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    tc = None
    if timing_cache is not None:
        tc = config.create_timing_cache(bytes(timing_cache))
        config.set_timing_cache(tc, ignore_mismatch=False)
    for spec in profiles:
        profile = builder.create_optimization_profile()
        for name, (mn, opt, mx) in spec.items():
            profile.set_shape(name, mn, opt, mx)
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build serialized network")
    if timing_cache is not None and tc is not None:
        timing_cache[:] = bytes(tc.serialize())
    return bytes(serialized)
