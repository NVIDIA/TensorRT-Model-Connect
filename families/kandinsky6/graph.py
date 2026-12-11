# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph primitives with explicit FP32 precision boundaries."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import tensorrt as trt

    from .checkpoint import SafetensorsStore


class _StreamWriter:
    """Adapter bridging Python file-like binary streams to trt.IStreamWriter."""

    def __new__(cls, stream):
        import tensorrt as trt

        class Writer(trt.IStreamWriter):
            def __init__(self, target):
                super().__init__()
                self._target = target
                self.bytes_written = 0

            def write(self, data):
                n = self._target.write(data)
                self.bytes_written += int(n)
                return n

        return Writer(stream)


class Graph:
    """Strongly typed TensorRT network builder for Kandinsky 6 subgraphs."""

    def __init__(
        self,
        store: SafetensorsStore | None,
        logger: trt.Logger,
        *,
        workspace_bytes: int | None = None,
        opt_level: int = 3,
    ) -> None:
        import tensorrt as trt

        self.trt = trt
        self.store = store
        self.builder = trt.Builder(logger)
        self.net = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.workspace_bytes = workspace_bytes
        self.opt_level = opt_level
        self._profile_bounds: dict[
            str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
        ] = {}

    def add_input(
        self,
        name: str,
        dtype: trt.DataType,
        shape: tuple[int, ...],
        *,
        bounds: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> trt.ITensor:
        tensor = self.net.add_input(name, dtype, shape)
        if any(d == -1 for d in shape):
            if bounds is None:
                raise ValueError(f"Dynamic input {name!r} requires explicit (min, opt, max) bounds")
            self._profile_bounds[name] = bounds
        return tensor

    def mark_output(
        self, tensor: trt.ITensor, name: str, dtype: trt.DataType | None = None
    ) -> trt.ITensor:
        if dtype is not None:
            tensor = self.cast(tensor, dtype)
        tensor.name = name
        self.net.mark_output(tensor)
        return tensor

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return tensor if tensor.dtype == dtype else self.net.add_cast(tensor, dtype).get_output(0)

    def const(self, array: np.ndarray, dtype: trt.DataType | None = None) -> trt.ITensor:
        trt = self.trt
        if dtype == trt.int32:
            arr = np.ascontiguousarray(array, dtype=np.int32)
            return self.net.add_constant(arr.shape, arr).get_output(0)
        arr = np.ascontiguousarray(array, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite float32 constant passed to TensorRT graph")
        if dtype == trt.bfloat16 and arr.size and float(np.max(np.abs(arr))) > 3.38953139e38:
            raise ValueError("Float32 constant overflows bfloat16 destination dtype")
        if dtype == trt.float16 and arr.size and float(np.max(np.abs(arr))) > 65504.0:
            raise ValueError("Float32 constant overflows float16 destination dtype")
        out = self.net.add_constant(arr.shape, arr).get_output(0)
        return out if dtype is None or dtype == trt.float32 else self.cast(out, dtype)

    def scalar(self, value: float, rank: int, dtype: trt.DataType) -> trt.ITensor:
        return self.const(np.full((1,) * rank, value, dtype=np.float32), dtype)

    def reshape(self, tensor: trt.ITensor, shape: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, perm: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        layer.second_transpose = perm
        return layer.get_output(0)

    def shuffle(
        self,
        tensor: trt.ITensor,
        *,
        first: tuple[int, ...] | None = None,
        reshape: tuple[int, ...] | None = None,
        second: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        if first is not None:
            layer.first_transpose = first
        if reshape is not None:
            layer.reshape_dims = reshape
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def gather(self, data: trt.ITensor, indices: trt.ITensor, axis: int = 0) -> trt.ITensor:
        return self.net.add_gather(data, indices, axis).get_output(0)

    def slice_channels(
        self, tensor: trt.ITensor, start: int, count: int, *, axis: int = -1
    ) -> trt.ITensor:
        resolved_axis = len(tensor.shape) + axis if axis < 0 else axis
        idx = self.const(np.arange(start, start + count, dtype=np.int32), self.trt.int32)
        return self.gather(tensor, idx, resolved_axis)

    def slice_static(
        self,
        tensor: trt.ITensor,
        start: tuple[int, ...],
        shape: tuple[int, ...],
        stride: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        if any(s < 0 for s in start):
            raise ValueError(f"slice_static start indices must be non-negative, got {start}")
        if stride is None:
            stride = (1,) * len(start)
        return self.net.add_slice(tensor, start, shape, stride).get_output(0)

    def pad_replicate_axis(
        self,
        tensor: trt.ITensor,
        axis: int,
        pad_before: int,
        pad_after: int,
    ) -> trt.ITensor:
        """Exact `F.pad(..., mode='replicate')` along one static axis via clamped gather."""
        if pad_before == 0 and pad_after == 0:
            return tensor
        dim = int(tensor.shape[axis])
        if dim <= 0:
            raise ValueError(f"pad_replicate_axis requires positive static axis dim, got {dim}")
        idx = np.clip(np.arange(-pad_before, dim + pad_after, dtype=np.int32), 0, dim - 1)
        return self.gather(tensor, self.const(idx, self.trt.int32), axis=axis)

    def binop_fp32(
        self,
        a: trt.ITensor,
        b: trt.ITensor | float,
        op: trt.ElementWiseOperation,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        trt = self.trt
        af = self.cast(a, trt.float32)
        bf = (
            self.cast(b, trt.float32)
            if isinstance(b, trt.ITensor)
            else self.scalar(float(b), len(a.shape), trt.float32)
        )
        res = self.net.add_elementwise(af, bf, op).get_output(0)
        return res if out_dtype is None else self.cast(res, out_dtype)

    def add(
        self, a: trt.ITensor, b: trt.ITensor | float, *, out_dtype: trt.DataType | None = None
    ) -> trt.ITensor:
        return self.binop_fp32(
            a, b, self.trt.ElementWiseOperation.SUM, out_dtype=out_dtype or a.dtype
        )

    def sub(
        self, a: trt.ITensor, b: trt.ITensor | float, *, out_dtype: trt.DataType | None = None
    ) -> trt.ITensor:
        return self.binop_fp32(
            a, b, self.trt.ElementWiseOperation.SUB, out_dtype=out_dtype or a.dtype
        )

    def mul(
        self, a: trt.ITensor, b: trt.ITensor | float, *, out_dtype: trt.DataType | None = None
    ) -> trt.ITensor:
        return self.binop_fp32(
            a, b, self.trt.ElementWiseOperation.PROD, out_dtype=out_dtype or a.dtype
        )

    def div(
        self, a: trt.ITensor, b: trt.ITensor | float, *, out_dtype: trt.DataType | None = None
    ) -> trt.ITensor:
        return self.binop_fp32(
            a, b, self.trt.ElementWiseOperation.DIV, out_dtype=out_dtype or a.dtype
        )

    def matmul(
        self,
        a: trt.ITensor,
        b: trt.ITensor,
        *,
        transpose_a: bool = False,
        transpose_b: bool = False,
    ) -> trt.ITensor:
        trt = self.trt
        return self.net.add_matrix_multiply(
            a,
            trt.MatrixOperation.TRANSPOSE if transpose_a else trt.MatrixOperation.NONE,
            b,
            trt.MatrixOperation.TRANSPOSE if transpose_b else trt.MatrixOperation.NONE,
        ).get_output(0)

    def linear(
        self,
        x: trt.ITensor,
        prefix: str,
        *,
        compute_dtype: trt.DataType | None = None,
        bias: bool = True,
    ) -> trt.ITensor:
        assert self.store is not None
        dtype = x.dtype if compute_dtype is None else compute_dtype
        x_in = self.cast(x, dtype)
        w = self.const(self.store.read_f32(f"{prefix}.weight"), dtype)
        # Broadcast 2D weight [out, in] across leading dimensions of x_in if rank > 2.
        if len(x_in.shape) > 2:
            w = self.reshape(w, (1,) * (len(x_in.shape) - 2) + tuple(w.shape))
        out = self.matmul(x_in, w, transpose_b=True)
        if bias and f"{prefix}.bias" in self.store.headers:
            b_arr = self.store.read_f32(f"{prefix}.bias").reshape(
                (1,) * (len(out.shape) - 1) + (-1,)
            )
            b_t = self.const(b_arr, dtype)
            out = self.net.add_elementwise(out, b_t, self.trt.ElementWiseOperation.SUM).get_output(
                0
            )
        return out

    def silu(self, x: trt.ITensor, *, out_dtype: trt.DataType | None = None) -> trt.ITensor:
        trt = self.trt
        xf = self.cast(x, trt.float32)
        sig = self.net.add_activation(xf, trt.ActivationType.SIGMOID).get_output(0)
        prod = self.net.add_elementwise(xf, sig, trt.ElementWiseOperation.PROD).get_output(0)
        return self.cast(prod, x.dtype if out_dtype is None else out_dtype)

    def gelu_exact(self, x: trt.ITensor, *, out_dtype: trt.DataType | None = None) -> trt.ITensor:
        trt = self.trt
        xf = self.cast(x, trt.float32)
        inv_sqrt2 = self.scalar(float(1.0 / math.sqrt(2.0)), len(xf.shape), trt.float32)
        erf = self.net.add_unary(
            self.net.add_elementwise(xf, inv_sqrt2, trt.ElementWiseOperation.PROD).get_output(0),
            trt.UnaryOperation.ERF,
        ).get_output(0)
        half = self.scalar(0.5, len(xf.shape), trt.float32)
        one = self.scalar(1.0, len(xf.shape), trt.float32)
        plus_one = self.net.add_elementwise(erf, one, trt.ElementWiseOperation.SUM).get_output(0)
        res = self.net.add_elementwise(
            self.net.add_elementwise(xf, half, trt.ElementWiseOperation.PROD).get_output(0),
            plus_one,
            trt.ElementWiseOperation.PROD,
        ).get_output(0)
        return self.cast(res, x.dtype if out_dtype is None else out_dtype)

    def quick_gelu(self, x: trt.ITensor, *, out_dtype: trt.DataType | None = None) -> trt.ITensor:
        trt = self.trt
        xf = self.cast(x, trt.float32)
        c = self.scalar(1.702, len(xf.shape), trt.float32)
        sig = self.net.add_activation(
            self.net.add_elementwise(xf, c, trt.ElementWiseOperation.PROD).get_output(0),
            trt.ActivationType.SIGMOID,
        ).get_output(0)
        res = self.net.add_elementwise(xf, sig, trt.ElementWiseOperation.PROD).get_output(0)
        return self.cast(res, x.dtype if out_dtype is None else out_dtype)

    def _hypot_denom(
        self, nonneg_var: trt.ITensor, inv_scale: trt.ITensor, eps: float
    ) -> trt.ITensor:
        """Compute `sqrt(nonneg_var + (inv_scale * sqrt(eps))^2)` without `inv_scale^2` underflow."""
        trt = self.trt
        rank = len(nonneg_var.shape)
        s = self.net.add_unary(nonneg_var, trt.UnaryOperation.SQRT).get_output(0)
        e = self.mul(inv_scale, float(math.sqrt(eps)), out_dtype=trt.float32)
        tiny_floor = self.const(np.full((1,) * rank, 1.1754944e-38, dtype=np.float32), trt.float32)
        e_safe = self.net.add_elementwise(e, tiny_floor, trt.ElementWiseOperation.MAX).get_output(0)
        m = self.net.add_elementwise(s, e_safe, trt.ElementWiseOperation.MAX).get_output(0)
        s_div = self.net.add_elementwise(s, m, trt.ElementWiseOperation.DIV).get_output(0)
        e_div = self.net.add_elementwise(e_safe, m, trt.ElementWiseOperation.DIV).get_output(0)
        sum_sq = self.net.add_elementwise(
            self.net.add_elementwise(s_div, s_div, trt.ElementWiseOperation.PROD).get_output(0),
            self.net.add_elementwise(e_div, e_div, trt.ElementWiseOperation.PROD).get_output(0),
            trt.ElementWiseOperation.SUM,
        ).get_output(0)
        return self.net.add_elementwise(
            m,
            self.net.add_unary(sum_sq, trt.UnaryOperation.SQRT).get_output(0),
            trt.ElementWiseOperation.PROD,
        ).get_output(0)

    def rms_norm(
        self,
        x: trt.ITensor,
        weight_name: str,
        eps: float,
        *,
        round_before_weight: bool = False,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        assert self.store is not None
        trt = self.trt
        target_dtype = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        axis_mask = 1 << (len(xf.shape) - 1)
        abs_x = self.net.add_unary(xf, trt.UnaryOperation.ABS).get_output(0)
        row_max = self.net.add_reduce(abs_x, trt.ReduceOperation.MAX, axis_mask, True).get_output(0)
        one_c = self.const(np.ones((1,) * len(xf.shape), dtype=np.float32), trt.float32)
        scale = self.net.add_elementwise(row_max, one_c, trt.ElementWiseOperation.MAX).get_output(0)
        inv_scale = self.net.add_unary(scale, trt.UnaryOperation.RECIP).get_output(0)
        u = self.net.add_elementwise(xf, inv_scale, trt.ElementWiseOperation.PROD).get_output(0)
        sq = self.net.add_elementwise(u, u, trt.ElementWiseOperation.PROD).get_output(0)
        mean = self.net.add_reduce(sq, trt.ReduceOperation.AVG, axis_mask, True).get_output(0)
        denom = self._hypot_denom(mean, inv_scale, eps)
        normed = self.net.add_elementwise(u, denom, trt.ElementWiseOperation.DIV).get_output(0)
        w_arr = self.store.read_f32(weight_name).reshape((1,) * (len(xf.shape) - 1) + (-1,))
        if round_before_weight:
            normed_b = self.cast(normed, target_dtype)
            w_t = self.const(w_arr, target_dtype)
            return self.mul(normed_b, w_t, out_dtype=target_dtype)
        w_t = self.const(w_arr, trt.float32)
        scaled = self.net.add_elementwise(normed, w_t, trt.ElementWiseOperation.PROD).get_output(0)
        return self.cast(scaled, target_dtype)

    def layer_norm(
        self,
        x: trt.ITensor,
        prefix: str | None,
        eps: float = 1e-5,
        *,
        affine: bool = True,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        trt = self.trt
        target_dtype = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        axis_mask = 1 << (len(xf.shape) - 1)
        abs_x = self.net.add_unary(xf, trt.UnaryOperation.ABS).get_output(0)
        row_max = self.net.add_reduce(abs_x, trt.ReduceOperation.MAX, axis_mask, True).get_output(0)
        one_c = self.const(np.ones((1,) * len(xf.shape), dtype=np.float32), trt.float32)
        scale = self.net.add_elementwise(row_max, one_c, trt.ElementWiseOperation.MAX).get_output(0)
        inv_scale = self.net.add_unary(scale, trt.UnaryOperation.RECIP).get_output(0)
        u = self.net.add_elementwise(xf, inv_scale, trt.ElementWiseOperation.PROD).get_output(0)
        mean = self.net.add_reduce(u, trt.ReduceOperation.AVG, axis_mask, True).get_output(0)
        centered = self.net.add_elementwise(u, mean, trt.ElementWiseOperation.SUB).get_output(0)
        var = self.net.add_reduce(
            self.net.add_elementwise(centered, centered, trt.ElementWiseOperation.PROD).get_output(
                0
            ),
            trt.ReduceOperation.AVG,
            axis_mask,
            True,
        ).get_output(0)
        denom = self._hypot_denom(var, inv_scale, eps)
        normed = self.net.add_elementwise(centered, denom, trt.ElementWiseOperation.DIV).get_output(
            0
        )
        if affine:
            assert self.store is not None and prefix is not None
            shape = (1,) * (len(xf.shape) - 1) + (-1,)
            w = self.const(self.store.read_f32(f"{prefix}.weight").reshape(shape), trt.float32)
            b = self.const(self.store.read_f32(f"{prefix}.bias").reshape(shape), trt.float32)
            normed = self.net.add_elementwise(
                self.net.add_elementwise(normed, w, trt.ElementWiseOperation.PROD).get_output(0),
                b,
                trt.ElementWiseOperation.SUM,
            ).get_output(0)
        return self.cast(normed, target_dtype)

    def group_norm_nd(
        self,
        x: trt.ITensor,
        prefix: str,
        num_groups: int,
        eps: float = 1e-6,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Exact FP32 GroupNorm over [N, C, ...spatial...]."""
        assert self.store is not None
        trt = self.trt
        target_dtype = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        orig_shape = tuple(int(d) for d in xf.shape)
        n_batch, channels = orig_shape[0], orig_shape[1]
        # Reduce `(N, G, C // G, *spatial)` axis-by-axis from right to left (each axis <= 1024)
        # instead of flattening `(C // G) * prod(spatial)` into one multi-million-element axis,
        # avoiding TensorRT multi-CTA atomic reduction non-determinism while improving pairwise accuracy.
        g_nd = self.reshape(xf, (n_batch, num_groups, channels // num_groups, *orig_shape[2:]))

        def _reduce_group_axes(tensor: trt.ITensor, op: trt.ReduceOperation) -> trt.ITensor:
            cur = tensor
            for ax in range(len(cur.shape) - 1, 1, -1):
                cur = self.net.add_reduce(cur, op, 1 << ax, True).get_output(0)
            return cur

        abs_g = self.net.add_unary(g_nd, trt.UnaryOperation.ABS).get_output(0)
        grp_max = _reduce_group_axes(abs_g, trt.ReduceOperation.MAX)
        one_c = self.const(np.ones((1,) * len(g_nd.shape), dtype=np.float32), trt.float32)
        scale = self.net.add_elementwise(grp_max, one_c, trt.ElementWiseOperation.MAX).get_output(0)
        inv_scale = self.net.add_unary(scale, trt.UnaryOperation.RECIP).get_output(0)
        u = self.net.add_elementwise(g_nd, inv_scale, trt.ElementWiseOperation.PROD).get_output(0)
        mean = _reduce_group_axes(u, trt.ReduceOperation.AVG)
        centered = self.net.add_elementwise(u, mean, trt.ElementWiseOperation.SUB).get_output(0)
        var = _reduce_group_axes(
            self.net.add_elementwise(centered, centered, trt.ElementWiseOperation.PROD).get_output(
                0
            ),
            trt.ReduceOperation.AVG,
        )
        denom = self._hypot_denom(var, inv_scale, eps)
        normed = self.reshape(
            self.net.add_elementwise(centered, denom, trt.ElementWiseOperation.DIV).get_output(0),
            orig_shape,
        )
        bshape = (1, channels) + (1,) * (len(orig_shape) - 2)
        w = self.const(self.store.read_f32(f"{prefix}.weight").reshape(bshape), trt.float32)
        b = self.const(self.store.read_f32(f"{prefix}.bias").reshape(bshape), trt.float32)
        out = self.net.add_elementwise(
            self.net.add_elementwise(normed, w, trt.ElementWiseOperation.PROD).get_output(0),
            b,
            trt.ElementWiseOperation.SUM,
        ).get_output(0)
        return self.cast(out, target_dtype)

    def clamp(self, x: trt.ITensor, lo: float, hi: float) -> trt.ITensor:
        layer = self.net.add_activation(x, self.trt.ActivationType.CLIP)
        layer.alpha = float(lo)
        layer.beta = float(hi)
        return layer.get_output(0)

    def rope_rotate_half(self, x: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor) -> trt.ITensor:
        """Qwen2.5-VL rotate-half RoPE preserving PyTorch's per-product BF16 rounding boundaries."""
        dim = int(x.shape[-1])
        half = dim // 2
        cos_b = self.cast(cos, x.dtype)
        sin_b = self.cast(sin, x.dtype)
        x1 = self.slice_channels(x, 0, half)
        x2 = self.slice_channels(x, half, half)
        neg_x2 = self.mul(x2, -1.0, out_dtype=x.dtype)
        rotated = self.concat([neg_x2, x1], axis=len(x.shape) - 1)
        p1 = self.mul(x, cos_b, out_dtype=x.dtype)
        p2 = self.mul(rotated, sin_b, out_dtype=x.dtype)
        return self.add(p1, p2, out_dtype=x.dtype)

    def rope_interleaved_2x2(
        self, x: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor
    ) -> trt.ITensor:
        """Kandinsky 6 adjacent-pair 2x2 RoPE in FP32 (`apply_rotary`), cast back to x.dtype.

        `x`: [B, S, H, D]
        `cos`, `sin`: [1, S, 1, D // 2] in FP32
        """
        trt = self.trt
        b, _, h, d = (int(v) for v in x.shape)
        half = d // 2
        xf = self.cast(x, trt.float32)
        even_idx = self.const(np.arange(0, d, 2, dtype=np.int32), trt.int32)
        odd_idx = self.const(np.arange(1, d, 2, dtype=np.int32), trt.int32)
        even = self.gather(xf, even_idx, 3)  # [B, S, H, D//2]
        odd = self.gather(xf, odd_idx, 3)  # [B, S, H, D//2]
        cf = self.cast(cos, trt.float32)
        sf = self.cast(sin, trt.float32)
        out_even = self.sub(
            self.mul(even, cf, out_dtype=trt.float32),
            self.mul(odd, sf, out_dtype=trt.float32),
            out_dtype=trt.float32,
        )
        out_odd = self.add(
            self.mul(even, sf, out_dtype=trt.float32),
            self.mul(odd, cf, out_dtype=trt.float32),
            out_dtype=trt.float32,
        )
        # Interleave [out_even, out_odd] along last axis -> [B, S, H, D//2, 2] -> [B, S, H, D]
        e5 = self.reshape(out_even, (b, -1, h, half, 1))
        o5 = self.reshape(out_odd, (b, -1, h, half, 1))
        stacked = self.concat([e5, o5], axis=4)
        merged = self.reshape(stacked, (b, -1, h, d))
        return self.cast(merged, x.dtype)

    def sdpa_fused(
        self,
        q_bshd: trt.ITensor,
        k_bshd: trt.ITensor,
        v_bshd: trt.ITensor,
        *,
        mask: trt.ITensor | None = None,
        is_causal: bool = False,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Fused FP32-accumulated attention via TensorRT IAttention (`head_dim <= 256`)."""
        trt = self.trt
        target_dtype = q_bshd.dtype if out_dtype is None else out_dtype
        head_dim = int(q_bshd.shape[3])
        q = self.transpose(self.cast(q_bshd, trt.float32), (0, 2, 1, 3))
        k = self.transpose(self.cast(k_bshd, trt.float32), (0, 2, 1, 3))
        v = self.transpose(self.cast(v_bshd, trt.float32), (0, 2, 1, 3))
        q_scaled = self.mul(q, float(head_dim**-0.5), out_dtype=trt.float32)
        attn = self.net.add_attention(
            q_scaled,
            k,
            v,
            trt.AttentionNormalizationOp.SOFTMAX,
            is_causal,
        )
        attn.decomposable = True
        if mask is not None:
            attn.mask = self.cast(mask, trt.float32)
        out_bhsd = attn.get_output(0)
        out_bshd = self.transpose(out_bhsd, (0, 2, 1, 3))
        return self.cast(out_bshd, target_dtype)

    def mask_attention_scores(self, scores: trt.ITensor, mask: trt.ITensor) -> trt.ITensor:
        """Select `-FLT_MAX` wherever additive `mask < -0.5` so large masked logits never leak."""
        trt = self.trt
        rank = len(scores.shape)
        mf = self.cast(mask, trt.float32)
        thresh = self.const(np.full((1,) * rank, -0.5, dtype=np.float32), trt.float32)
        keep = self.net.add_elementwise(mf, thresh, trt.ElementWiseOperation.GREATER).get_output(0)
        neg_max = self.const(
            np.full((1,) * rank, -float(np.finfo(np.float32).max), dtype=np.float32), trt.float32
        )
        return self.net.add_select(keep, scores, neg_max).get_output(0)

    def sdpa_explicit_fp32(
        self,
        q_bhsd: trt.ITensor,
        k_bhsd: trt.ITensor,
        v_bhsd: trt.ITensor,
        *,
        mask: trt.ITensor | None = None,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Explicit FP32 matmul-softmax-matmul for masked and wide-head attention."""
        trt = self.trt
        target_dtype = q_bhsd.dtype if out_dtype is None else out_dtype
        head_dim = int(q_bhsd.shape[3])
        qf = self.mul(self.cast(q_bhsd, trt.float32), float(head_dim**-0.5), out_dtype=trt.float32)
        kf = self.cast(k_bhsd, trt.float32)
        vf = self.cast(v_bhsd, trt.float32)
        scores = self.matmul(qf, kf, transpose_b=True)
        if mask is not None:
            scores = self.mask_attention_scores(scores, mask)
            # Guard `vf` against `0.0 * (±Inf/NaN) -> NaN` on ANY masked (q, k) pair, including
            # causal future keys visible to later queries: replace non-finite `vf` entries with 0.0
            # for the matmul, and propagate NaN strictly to queries `q` whose unmasked keys contain
            # a non-finite value!
            fmax_c = self.const(
                np.full((1, 1, 1, 1), float(np.finfo(np.float32).max), dtype=np.float32),
                trt.float32,
            )
            abs_vf = self.net.add_unary(vf, trt.UnaryOperation.ABS).get_output(0)
            not_gt = self.net.add_unary(
                self.net.add_elementwise(
                    abs_vf, fmax_c, trt.ElementWiseOperation.GREATER
                ).get_output(0),
                trt.UnaryOperation.NOT,
            ).get_output(0)
            is_num = self.net.add_elementwise(vf, vf, trt.ElementWiseOperation.EQUAL).get_output(0)
            vf_is_finite = self.net.add_elementwise(
                is_num, not_gt, trt.ElementWiseOperation.AND
            ).get_output(0)
            zero_c = self.const(np.zeros((1, 1, 1, 1), dtype=np.float32), trt.float32)
            one_c = self.const(np.ones((1, 1, 1, 1), dtype=np.float32), trt.float32)
            vf_safe = self.net.add_select(vf_is_finite, vf, zero_c).get_output(0)
            bad_kd = self.net.add_select(vf_is_finite, zero_c, one_c).get_output(0)

            mf = self.cast(mask, trt.float32)
            thresh_c = self.const(np.full((1, 1, 1, 1), -0.5, dtype=np.float32), trt.float32)
            keep_qk = self.net.add_elementwise(
                mf, thresh_c, trt.ElementWiseOperation.GREATER
            ).get_output(0)
            keep_f = self.net.add_select(keep_qk, one_c, zero_c).get_output(0)
            bad_qd = self.matmul(keep_f, bad_kd, transpose_b=False)

            sm = self.net.add_softmax(scores)
            sm.axes = 1 << 3
            probs = sm.get_output(0)
            # Zero any query row where ALL keys are masked (`reduce_max(keep_f, axis=3) == 0.0`)!
            any_keep = self.net.add_elementwise(
                self.net.add_reduce(keep_f, trt.ReduceOperation.MAX, 1 << 3, True).get_output(0),
                zero_c,
                trt.ElementWiseOperation.GREATER,
            ).get_output(0)
            ctx_safe = self.net.add_select(
                any_keep, self.matmul(probs, vf_safe, transpose_b=False), zero_c
            ).get_output(0)
            has_bad = self.net.add_elementwise(
                bad_qd, zero_c, trt.ElementWiseOperation.GREATER
            ).get_output(0)
            nan_v = self.net.add_elementwise(
                zero_c, zero_c, trt.ElementWiseOperation.DIV
            ).get_output(0)
            ctx = self.net.add_select(has_bad, nan_v, ctx_safe).get_output(0)
            return self.cast(ctx, target_dtype)
        sm = self.net.add_softmax(scores)
        sm.axes = 1 << 3
        probs = sm.get_output(0)
        ctx = self.matmul(probs, vf, transpose_b=False)
        return self.cast(ctx, target_dtype)

    def save(self, stream) -> int:
        trt = self.trt
        cfg = self.builder.create_builder_config()
        cfg.builder_optimization_level = self.opt_level
        if self.workspace_bytes is not None:
            cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_bytes)
        cfg.clear_flag(trt.BuilderFlag.TF32)
        if self._profile_bounds:
            profile = self.builder.create_optimization_profile()
            for name, (lo, opt, hi) in self._profile_bounds.items():
                profile.set_shape(name, lo, opt, hi)
            cfg.add_optimization_profile(profile)
        writer = _StreamWriter(stream)
        if not self.builder.build_serialized_network_to_stream(self.net, cfg, writer):
            raise RuntimeError("TensorRT failed to serialize Kandinsky 6 subgraph")
        return int(writer.bytes_written)
