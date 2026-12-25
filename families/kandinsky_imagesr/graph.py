# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph primitives for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import tensorrt as trt

    from .checkpoint import SafetensorsStore


class _StreamWriter:
    """Adapter bridging Python binary streams to trt.IStreamWriter."""

    def __new__(cls, stream):
        import tensorrt as trt

        class Writer(trt.IStreamWriter):
            def __init__(self, target):
                super().__init__()
                self._target = target
                self.bytes_written = 0

            def write(self, data):
                written = self._target.write(data)
                self.bytes_written += int(written)
                return written

        return Writer(stream)


class Graph:
    """Strongly typed TensorRT network builder with explicit FP32 precision boundaries."""

    def __init__(
        self,
        store: SafetensorsStore | None,
        logger: trt.Logger,
        *,
        workspace_bytes: int | None = None,
        opt_level: int = 3,
        quantized: dict[str, float] | None = None,
    ) -> None:
        import tensorrt as trt

        self.trt = trt
        self.store = store
        # Projections built as FP8 GEMMs: {name: activation scale} from
        # quantization.quantized_projections; every other linear stays as declared.
        self.quantized = dict(quantized or {})
        # Buffers that TensorRT constants point to until the plan is built.
        self.keep_alive: list = []
        self.builder = trt.Builder(logger)
        self.net = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.workspace_bytes = workspace_bytes
        self.opt_level = opt_level

    def add_input(self, name: str, dtype: trt.DataType, shape: tuple[int, ...]) -> trt.ITensor:
        tensor = self.net.add_input(name, dtype, shape)
        tensor.allowed_formats = 1 << int(self.trt.TensorFormat.LINEAR)
        return tensor

    def mark_output(
        self, tensor: trt.ITensor, name: str, dtype: trt.DataType | None = None
    ) -> trt.ITensor:
        if dtype is not None:
            tensor = self.cast(tensor, dtype)
        tensor.name = name
        tensor.allowed_formats = 1 << int(self.trt.TensorFormat.LINEAR)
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
        input_scale = self.quantized.get(prefix)
        if input_scale is not None:
            from .quantization import quantized_linear

            has_bias = bias and f"{prefix}.bias" in self.store.headers
            return quantized_linear(
                self,
                x_in,
                self.store.read_f32(f"{prefix}.weight"),
                self.store.read_f32(f"{prefix}.bias") if has_bias else None,
                input_scale,
            )
        w = self.const(self.store.read_f32(f"{prefix}.weight"), dtype)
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

    def conv2d(
        self,
        x: trt.ITensor,
        prefix: str,
        *,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        compute_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        assert self.store is not None
        trt = self.trt
        dtype = x.dtype if compute_dtype is None else compute_dtype
        x_in = self.cast(x, dtype)
        w_arr = self.store.read_f32(f"{prefix}.weight")
        out_ch, _, kh, kw = w_arr.shape
        w_t = self.const(w_arr, dtype)
        layer = self.net.add_convolution_nd(
            x_in,
            out_ch,
            (kh, kw),
            trt.Weights(),
            trt.Weights(),
        )
        layer.set_input(1, w_t)
        layer.stride_nd = stride
        layer.padding_nd = padding
        out = layer.get_output(0)
        if f"{prefix}.bias" in self.store.headers:
            b_t = self.const(self.store.read_f32(f"{prefix}.bias").reshape(1, out_ch, 1, 1), dtype)
            out = self.net.add_elementwise(out, b_t, trt.ElementWiseOperation.SUM).get_output(0)
        return out

    def pad_zero_bottom_right(self, x: trt.ITensor, pad_bottom: int, pad_right: int) -> trt.ITensor:
        layer = self.net.add_padding_nd(x, (0, 0), (pad_bottom, pad_right))
        return layer.get_output(0)

    def nearest_upsample_2x(self, x: trt.ITensor) -> trt.ITensor:
        trt = self.trt
        layer = self.net.add_resize(x)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.scales = [1.0, 1.0, 2.0, 2.0]
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        return layer.get_output(0)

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

    def clamp(self, x: trt.ITensor, lo: float, hi: float) -> trt.ITensor:
        layer = self.net.add_activation(x, self.trt.ActivationType.CLIP)
        layer.alpha = float(lo)
        layer.beta = float(hi)
        return layer.get_output(0)

    def _hypot_denom(
        self, nonneg_var: trt.ITensor, inv_scale: trt.ITensor, eps: float
    ) -> trt.ITensor:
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
        w_t = self.const(w_arr, trt.float32)
        scaled = self.net.add_elementwise(normed, w_t, trt.ElementWiseOperation.PROD).get_output(0)
        return self.cast(scaled, target_dtype)

    def layer_norm(
        self,
        x: trt.ITensor,
        *,
        eps: float = 1e-5,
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
        return self.cast(normed, target_dtype)

    def group_norm_2d(
        self,
        x: trt.ITensor,
        prefix: str,
        num_groups: int,
        eps: float = 1e-6,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        assert self.store is not None
        trt = self.trt
        target_dtype = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, trt.float32)
        n_batch, channels, height, width = (int(d) for d in xf.shape)
        g_nd = self.reshape(xf, (n_batch, num_groups, channels // num_groups, height, width))

        def _reduce(tensor: trt.ITensor, op: trt.ReduceOperation) -> trt.ITensor:
            cur = tensor
            for ax in (4, 3, 2):
                cur = self.net.add_reduce(cur, op, 1 << ax, True).get_output(0)
            return cur

        abs_g = self.net.add_unary(g_nd, trt.UnaryOperation.ABS).get_output(0)
        grp_max = _reduce(abs_g, trt.ReduceOperation.MAX)
        one_c = self.const(np.ones((1, 1, 1, 1, 1), dtype=np.float32), trt.float32)
        scale = self.net.add_elementwise(grp_max, one_c, trt.ElementWiseOperation.MAX).get_output(0)
        inv_scale = self.net.add_unary(scale, trt.UnaryOperation.RECIP).get_output(0)
        u = self.net.add_elementwise(g_nd, inv_scale, trt.ElementWiseOperation.PROD).get_output(0)
        mean = _reduce(u, trt.ReduceOperation.AVG)
        centered = self.net.add_elementwise(u, mean, trt.ElementWiseOperation.SUB).get_output(0)
        var = _reduce(
            self.net.add_elementwise(centered, centered, trt.ElementWiseOperation.PROD).get_output(
                0
            ),
            trt.ReduceOperation.AVG,
        )
        denom = self._hypot_denom(var, inv_scale, eps)
        normed = self.reshape(
            self.net.add_elementwise(centered, denom, trt.ElementWiseOperation.DIV).get_output(0),
            (n_batch, channels, height, width),
        )
        w = self.const(
            self.store.read_f32(f"{prefix}.weight").reshape(1, channels, 1, 1), trt.float32
        )
        b = self.const(
            self.store.read_f32(f"{prefix}.bias").reshape(1, channels, 1, 1), trt.float32
        )
        out = self.net.add_elementwise(
            self.net.add_elementwise(normed, w, trt.ElementWiseOperation.PROD).get_output(0),
            b,
            trt.ElementWiseOperation.SUM,
        ).get_output(0)
        return self.cast(out, target_dtype)

    def rope_interleaved_2x2(
        self, x: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor
    ) -> trt.ITensor:
        trt = self.trt
        b, seq, h, d = (int(v) for v in x.shape)
        half = d // 2
        xf = self.cast(x, trt.float32)
        even_idx = self.const(np.arange(0, d, 2, dtype=np.int32), trt.int32)
        odd_idx = self.const(np.arange(1, d, 2, dtype=np.int32), trt.int32)
        even = self.gather(xf, even_idx, 3)
        odd = self.gather(xf, odd_idx, 3)
        out_even = self.sub(
            self.mul(even, cos, out_dtype=trt.float32),
            self.mul(odd, sin, out_dtype=trt.float32),
            out_dtype=trt.float32,
        )
        out_odd = self.add(
            self.mul(even, sin, out_dtype=trt.float32),
            self.mul(odd, cos, out_dtype=trt.float32),
            out_dtype=trt.float32,
        )
        e5 = self.reshape(out_even, (b, seq, h, half, 1))
        o5 = self.reshape(out_odd, (b, seq, h, half, 1))
        stacked = self.concat([e5, o5], axis=4)
        merged = self.reshape(stacked, (b, seq, h, d))
        return self.cast(merged, x.dtype)

    def sdpa_fused(
        self,
        q_bshd: trt.ITensor,
        k_bshd: trt.ITensor,
        v_bshd: trt.ITensor,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        trt = self.trt
        target_dtype = q_bshd.dtype if out_dtype is None else out_dtype
        head_dim = int(q_bshd.shape[3])
        q = self.transpose(q_bshd, (0, 2, 1, 3))
        k = self.transpose(k_bshd, (0, 2, 1, 3))
        v = self.transpose(v_bshd, (0, 2, 1, 3))
        q_scaled = self.mul(q, float(head_dim**-0.5), out_dtype=q.dtype)
        attn = self.net.add_attention(
            q_scaled,
            k,
            v,
            trt.AttentionNormalizationOp.SOFTMAX,
            False,
        )
        attn.decomposable = True
        out_bhsd = attn.get_output(0)
        out_bshd = self.transpose(out_bhsd, (0, 2, 1, 3))
        return self.cast(out_bshd, target_dtype)

    def sdpa_explicit_fp32(
        self,
        q_bhsd: trt.ITensor,
        k_bhsd: trt.ITensor,
        v_bhsd: trt.ITensor,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        trt = self.trt
        target_dtype = q_bhsd.dtype if out_dtype is None else out_dtype
        head_dim = int(q_bhsd.shape[3])
        qf = self.mul(self.cast(q_bhsd, trt.float32), float(head_dim**-0.5), out_dtype=trt.float32)
        kf = self.cast(k_bhsd, trt.float32)
        vf = self.cast(v_bhsd, trt.float32)
        scores = self.matmul(qf, kf, transpose_b=True)
        sm = self.net.add_softmax(scores)
        sm.axes = 1 << (len(scores.shape) - 1)
        out = self.matmul(sm.get_output(0), vf)
        return self.cast(out, target_dtype)

    def save(self, stream) -> int:
        trt = self.trt
        config = self.builder.create_builder_config()
        config.builder_optimization_level = self.opt_level
        config.clear_flag(trt.BuilderFlag.TF32)
        if self.quantized:
            # Keep per-layer tactic names so the FP8 lowering can be inspected.
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if self.workspace_bytes is not None:
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_bytes)
        if hasattr(self.builder, "build_serialized_network_to_stream"):
            writer = _StreamWriter(stream)
            ok = self.builder.build_serialized_network_to_stream(self.net, config, writer)
            if not ok or writer.bytes_written == 0:
                raise RuntimeError("TensorRT failed to build serialized engine")
            return writer.bytes_written
        plan = self.builder.build_serialized_network(self.net, config)
        if plan is None:
            raise RuntimeError("TensorRT failed to build serialized engine")
        raw = bytes(plan)
        written = stream.write(raw)
        if written != len(raw):
            raise RuntimeError(f"Short write while saving engine: {written} != {len(raw)}")
        return len(raw)
