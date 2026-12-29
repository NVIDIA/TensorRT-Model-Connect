# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph primitives for LongCat-Video-Avatar 1.6."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import SafetensorsStore, f32_to_bf16_u16, load_lora_matrices

if TYPE_CHECKING:
    import tensorrt as trt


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
                n = self._target.write(data)
                self.bytes_written += int(n)
                return n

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
        self._pinned_arrays: list[np.ndarray] = []
        # Optional quantization.AvatarQuantContext: routes its projections through FP8.
        self.quant = None

    def add_input(self, name: str, dtype: trt.DataType, shape: tuple[int, ...]) -> trt.ITensor:
        return self.net.add_input(name, dtype, shape)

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

    def const_f32(self, array: np.ndarray) -> trt.ITensor:
        arr = np.ascontiguousarray(array, dtype=np.float32)
        self._pinned_arrays.append(arr)
        return self.net.add_constant(tuple(arr.shape), self.trt.Weights(arr)).get_output(0)

    def const_f16(self, array: np.ndarray) -> trt.ITensor:
        arr = np.ascontiguousarray(array, dtype=np.float16)
        self._pinned_arrays.append(arr)
        return self.net.add_constant(tuple(arr.shape), self.trt.Weights(arr)).get_output(0)

    def const_bf16(self, array: np.ndarray) -> trt.ITensor:
        u16 = (
            np.ascontiguousarray(array, dtype=np.uint16)
            if array.dtype == np.uint16
            else f32_to_bf16_u16(array)
        )
        self._pinned_arrays.append(u16)
        weights = self.trt.Weights(self.trt.bfloat16, u16.ctypes.data, int(u16.size))
        return self.net.add_constant(tuple(u16.shape), weights).get_output(0)

    def const_like(self, array: np.ndarray, dtype: trt.DataType) -> trt.ITensor:
        if dtype == self.trt.bfloat16:
            return self.const_bf16(array)
        if dtype == self.trt.float16:
            return self.const_f16(array)
        return self.const_f32(array)

    def scalar(self, value: float, rank: int, dtype: trt.DataType | None = None) -> trt.ITensor:
        dt = self.trt.float32 if dtype is None else dtype
        arr = np.full((1,) * rank, value, dtype=np.float32)
        return self.const_like(arr, dt)

    def weight(
        self,
        name: str,
        dtype: trt.DataType,
        *,
        store: SafetensorsStore | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        src = self.store if store is None else store
        if src is None:
            raise ValueError(f"No SafetensorsStore provided for weight {name!r}")
        if dtype == self.trt.bfloat16:
            arr = src.read_bf16_u16(name)
            if shape is not None:
                arr = arr.reshape(shape)
            return self.const_bf16(arr)
        if dtype == self.trt.float16:
            arr = src.read_f16(name)
            if shape is not None:
                arr = arr.reshape(shape)
            return self.const_f16(arr)
        arr = src.read_f32(name)
        if shape is not None:
            arr = arr.reshape(shape)
        return self.const_f32(arr)

    def raw_weights(
        self,
        array: np.ndarray,
        dtype: trt.DataType,
    ) -> trt.Weights:
        if dtype == self.trt.bfloat16:
            u16 = (
                np.ascontiguousarray(array, dtype=np.uint16)
                if array.dtype == np.uint16
                else f32_to_bf16_u16(array)
            )
            self._pinned_arrays.append(u16)
            return self.trt.Weights(self.trt.bfloat16, u16.ctypes.data, int(u16.size))
        if dtype == self.trt.float16:
            arr = np.ascontiguousarray(array, dtype=np.float16)
            self._pinned_arrays.append(arr)
            return self.trt.Weights(arr)
        arr = np.ascontiguousarray(array, dtype=np.float32)
        self._pinned_arrays.append(arr)
        return self.trt.Weights(arr)

    def reshape(self, tensor: trt.ITensor, shape: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, perm: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        layer.first_transpose = perm
        return layer.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        if len(tensors) == 1:
            return tensors[0]
        rank = len(tensors[0].shape)
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis if axis >= 0 else rank + axis
        return layer.get_output(0)

    def slice(
        self,
        tensor: trt.ITensor,
        start: tuple[int, ...],
        size: tuple[int, ...],
        stride: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        if stride is None:
            stride = (1,) * len(start)
        return self.net.add_slice(tensor, start, size, stride).get_output(0)

    def chunk(self, tensor: trt.ITensor, parts: int, axis: int) -> list[trt.ITensor]:
        shape = tuple(int(d) for d in tensor.shape)
        ax = axis if axis >= 0 else len(shape) + axis
        if shape[ax] % parts != 0:
            raise ValueError(f"Cannot chunk axis {ax} of size {shape[ax]} into {parts} parts")
        step = shape[ax] // parts
        out: list[trt.ITensor] = []
        for i in range(parts):
            start = [0] * len(shape)
            size = list(shape)
            start[ax] = i * step
            size[ax] = step
            out.append(self.slice(tensor, tuple(start), tuple(size)))
        return out

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, self.trt.ElementWiseOperation.SUM).get_output(0)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, self.trt.ElementWiseOperation.SUB).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, self.trt.ElementWiseOperation.PROD).get_output(0)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, self.trt.ElementWiseOperation.DIV).get_output(0)

    def neg(self, x: trt.ITensor) -> trt.ITensor:
        return self.net.add_unary(x, self.trt.UnaryOperation.NEG).get_output(0)

    def rsqrt(self, x: trt.ITensor) -> trt.ITensor:
        sqrt_x = self.net.add_unary(x, self.trt.UnaryOperation.SQRT).get_output(0)
        return self.net.add_unary(sqrt_x, self.trt.UnaryOperation.RECIP).get_output(0)

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        sig = self.net.add_activation(x, self.trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(x, sig)

    def relu(self, x: trt.ITensor) -> trt.ITensor:
        return self.net.add_activation(x, self.trt.ActivationType.RELU).get_output(0)

    def gelu_erf(self, x: trt.ITensor) -> trt.ITensor:
        """Exact GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) computed in FP32."""
        orig = x.dtype
        xf = self.cast(x, self.trt.float32)
        rank = len(xf.shape)
        inv_sqrt2 = self.scalar(1.0 / math.sqrt(2.0), rank)
        erf_val = self.net.add_unary(
            self.mul(xf, inv_sqrt2), self.trt.UnaryOperation.ERF
        ).get_output(0)
        half_x = self.mul(xf, self.scalar(0.5, rank))
        out = self.mul(half_x, self.add(self.scalar(1.0, rank), erf_val))
        return self.cast(out, orig)

    def gelu_tanh(self, x: trt.ITensor) -> trt.ITensor:
        """Tanh-approximated GELU (PyTorch GELU(approximate='tanh') / UMT5 gelu_new) in FP32."""
        orig = x.dtype
        xf = self.cast(x, self.trt.float32)
        rank = len(xf.shape)
        x3 = self.mul(self.mul(xf, xf), xf)
        inner = self.mul(
            self.scalar(math.sqrt(2.0 / math.pi), rank),
            self.add(xf, self.mul(self.scalar(0.044715, rank), x3)),
        )
        tanh_val = self.net.add_activation(inner, self.trt.ActivationType.TANH).get_output(0)
        out = self.mul(
            self.mul(xf, self.scalar(0.5, rank)),
            self.add(self.scalar(1.0, rank), tanh_val),
        )
        return self.cast(out, orig)

    def matmul(
        self,
        a: trt.ITensor,
        b: trt.ITensor,
        *,
        trans_a: bool = False,
        trans_b: bool = False,
    ) -> trt.ITensor:
        op_a = self.trt.MatrixOperation.TRANSPOSE if trans_a else self.trt.MatrixOperation.NONE
        op_b = self.trt.MatrixOperation.TRANSPOSE if trans_b else self.trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(a, op_a, b, op_b).get_output(0)

    def linear_const(
        self,
        x: trt.ITensor,
        weight: trt.ITensor,
        bias: trt.ITensor | None = None,
    ) -> trt.ITensor:
        rank = len(x.shape)
        w = weight
        if len(w.shape) < rank:
            w = self.reshape(w, (1,) * (rank - 2) + tuple(int(d) for d in w.shape))
        y = self.matmul(x, w, trans_b=True)
        if bias is not None:
            b = bias
            if len(b.shape) < rank:
                b = self.reshape(b, (1,) * (rank - 1) + (int(b.shape[-1]),))
            y = self.add(y, b)
        return y

    def linear(
        self,
        x: trt.ITensor,
        prefix: str,
        *,
        bias: bool = True,
        dtype: trt.DataType | None = None,
        store: SafetensorsStore | None = None,
    ) -> trt.ITensor:
        dt = x.dtype if dtype is None else dtype
        xc = self.cast(x, dt)
        src = self.store if store is None else store
        assert src is not None
        if self.quant is not None and self.quant.should_quantize(prefix):
            y = self.quant.linear(self, xc, src.read_f32(f"{prefix}.weight"), prefix)
            if bias and src.has(f"{prefix}.bias"):
                b = self.weight(f"{prefix}.bias", dt, store=src)
                y = self.add(y, self.reshape(b, (1,) * (len(y.shape) - 1) + (int(b.shape[-1]),)))
            return y
        w = self.weight(f"{prefix}.weight", dt, store=src)
        b = (
            self.weight(f"{prefix}.bias", dt, store=src)
            if (bias and src.has(f"{prefix}.bias"))
            else None
        )
        return self.linear_const(xc, w, b)

    def _apply_lora_branch_f32(
        self,
        x: trt.ITensor,
        down_f32: np.ndarray,
        up_blocks_f32: list[np.ndarray],
        alpha_scale: float,
        scale_1d: trt.ITensor,
        dt: trt.DataType,
    ) -> trt.ITensor:
        rank = len(x.shape)
        w_down = self.const_like(down_f32, dt)
        h = self.linear_const(x, w_down)
        if len(up_blocks_f32) == 1:
            w_up = self.const_like(up_blocks_f32[0], dt)
            out = self.linear_const(h, w_up)
        else:
            chunks = self.chunk(h, len(up_blocks_f32), axis=-1)
            outs = [
                self.linear_const(ch, self.const_like(up_arr, dt))
                for ch, up_arr in zip(chunks, up_blocks_f32)
            ]
            out = self.concat(outs, axis=-1)
        out_f32 = self.cast(out, self.trt.float32)
        sc_f32 = self.reshape(self.cast(scale_1d, self.trt.float32), (1,) * rank)
        if alpha_scale != 1.0:
            alpha_c = self.const_f32(np.full((1,) * rank, alpha_scale, dtype=np.float32))
            sc_f32 = self.mul(sc_f32, alpha_c)
        return self.mul(out_f32, sc_f32)

    def linear_with_dual_lora(
        self,
        x: trt.ITensor,
        module_name: str,
        *,
        lora_a_store: SafetensorsStore | None,
        lora_b_store: SafetensorsStore | None,
        lora_a_scale: trt.ITensor | None,
        lora_b_scale: trt.ITensor | None,
        bias: bool = True,
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Base linear + optional inline LoRA A (DMD) and LoRA B (OPSD) scaled and added in FP32."""
        dt = x.dtype if dtype is None else dtype
        xc = self.cast(x, dt)
        y = self.linear(xc, module_name, bias=bias, dtype=dt)
        la = (
            load_lora_matrices(lora_a_store, module_name)
            if lora_a_store is not None and lora_a_scale is not None
            else None
        )
        lb = (
            load_lora_matrices(lora_b_store, module_name)
            if lora_b_store is not None and lora_b_scale is not None
            else None
        )
        if la is None and lb is None:
            return y
        y_f32 = self.cast(y, self.trt.float32)
        if la is not None:
            assert lora_a_scale is not None
            y_f32 = self.add(
                y_f32, self._apply_lora_branch_f32(xc, la[0], la[1], la[2], lora_a_scale, dt)
            )
        if lb is not None:
            assert lora_b_scale is not None
            y_f32 = self.add(
                y_f32, self._apply_lora_branch_f32(xc, lb[0], lb[1], lb[2], lora_b_scale, dt)
            )
        return self.cast(y_f32, dt)

    def rms_norm_fp32(
        self,
        x: trt.ITensor,
        weight_name: str | None,
        eps: float,
        *,
        out_dtype: trt.DataType | None = None,
        store: SafetensorsStore | None = None,
    ) -> trt.ITensor:
        """RMSNorm with FP32 variance/rsqrt; weight multiply matches PyTorch RMSNorm_FP32 / T5LayerNorm."""
        dt_out = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, self.trt.float32)
        rank = len(xf.shape)
        axis_bit = 1 << (rank - 1)
        sq = self.mul(xf, xf)
        mean_sq = self.net.add_reduce(sq, self.trt.ReduceOperation.AVG, axis_bit, True).get_output(
            0
        )
        inv_rms = self.rsqrt(self.add(mean_sq, self.scalar(eps, rank)))
        normed = self.mul(xf, inv_rms)
        if weight_name is not None:
            w = self.weight(weight_name, self.trt.float32, store=store)
            w = self.reshape(w, (1,) * (rank - 1) + (int(w.shape[-1]),))
            normed = self.mul(normed, w)
        return self.cast(normed, dt_out)

    def layer_norm_fp32(
        self,
        x: trt.ITensor,
        weight_name: str | None,
        bias_name: str | None,
        eps: float,
        *,
        out_dtype: trt.DataType | None = None,
        store: SafetensorsStore | None = None,
    ) -> trt.ITensor:
        """Last-axis LayerNorm computed strictly in FP32."""
        dt_out = x.dtype if out_dtype is None else out_dtype
        xf = self.cast(x, self.trt.float32)
        rank = len(xf.shape)
        axis_bit = 1 << (rank - 1)
        mean = self.net.add_reduce(xf, self.trt.ReduceOperation.AVG, axis_bit, True).get_output(0)
        diff = self.sub(xf, mean)
        var = self.net.add_reduce(
            self.mul(diff, diff), self.trt.ReduceOperation.AVG, axis_bit, True
        ).get_output(0)
        normed = self.mul(diff, self.rsqrt(self.add(var, self.scalar(eps, rank))))
        if weight_name is not None:
            w = self.weight(weight_name, self.trt.float32, store=store)
            w = self.reshape(w, (1,) * (rank - 1) + (int(w.shape[-1]),))
            normed = self.mul(normed, w)
        if bias_name is not None:
            b = self.weight(bias_name, self.trt.float32, store=store)
            b = self.reshape(b, (1,) * (rank - 1) + (int(b.shape[-1]),))
            normed = self.add(normed, b)
        return self.cast(normed, dt_out)

    def modulate_fp32(
        self,
        x: trt.ITensor,
        shift: trt.ITensor,
        scale: trt.ITensor,
        *,
        eps: float = 1e-6,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Un-affined LayerNorm_FP32(x) * (scale + 1) + shift, cast to out_dtype."""
        dt_out = x.dtype if out_dtype is None else out_dtype
        normed = self.layer_norm_fp32(x, None, None, eps, out_dtype=self.trt.float32)
        one = self.scalar(1.0, len(normed.shape))
        out = self.add(self.mul(normed, self.add(scale, one)), shift)
        return self.cast(out, dt_out)

    def sdpa(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        *,
        scale: float | None = None,
        attn_bias: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """Scaled dot-product attention [B, H, SQ, D] x [B, H, SK, D] -> [B, H, SQ, D]."""
        work_dt = q.dtype
        head_dim = int(q.shape[-1])
        inv_sqrt = (1.0 / math.sqrt(float(head_dim))) if scale is None else scale
        if attn_bias is None and work_dt != self.trt.float32 and head_dim <= 256:
            q_scaled = (
                q if inv_sqrt == 1.0 else self.mul(q, self.scalar(inv_sqrt, len(q.shape), work_dt))
            )
            attn = self.net.add_attention(
                q_scaled,
                k,
                v,
                self.trt.AttentionNormalizationOp.SOFTMAX,
                False,
            )
            attn.decomposable = True
            return attn.get_output(0)
        qf = self.cast(q, self.trt.float32)
        kf = self.cast(k, self.trt.float32)
        vf = self.cast(v, self.trt.float32)
        if inv_sqrt != 1.0:
            qf = self.mul(qf, self.scalar(inv_sqrt, len(qf.shape), self.trt.float32))
        scores_f32 = self.matmul(qf, kf, trans_b=True)
        if attn_bias is not None:
            scores_f32 = self.add(scores_f32, self.cast(attn_bias, self.trt.float32))
        sm = self.net.add_softmax(scores_f32)
        sm.axes = 1 << (len(scores_f32.shape) - 1)
        ctx = self.matmul(sm.get_output(0), vf)
        return self.cast(ctx, work_dt)

    def apply_rope_3d_fp32(
        self,
        x: trt.ITensor,
        cos: trt.ITensor,
        sin: trt.ITensor,
    ) -> trt.ITensor:
        """Apply LongCat interleaved-pair 3D RoPE in FP32 and cast back to x.dtype."""
        orig = x.dtype
        xf = self.cast(x, self.trt.float32)
        b, h, s, d = (int(v) for v in xf.shape)
        pairs = self.reshape(xf, (b, h, s, d // 2, 2))
        x1 = self.slice(pairs, (0, 0, 0, 0, 0), (b, h, s, d // 2, 1))
        x2 = self.slice(pairs, (0, 0, 0, 0, 1), (b, h, s, d // 2, 1))
        rot = self.reshape(self.concat([self.neg(x2), x1], axis=-1), (b, h, s, d))
        out = self.add(self.mul(xf, cos), self.mul(rot, sin))
        return self.cast(out, orig)

    def conv1d(
        self,
        x: trt.ITensor,
        prefix: str,
        *,
        stride: int = 1,
        padding: int = 0,
        dtype: trt.DataType | None = None,
        store: SafetensorsStore | None = None,
    ) -> trt.ITensor:
        """1D convolution [B, C, L] -> [B, C_out, L_out] lowered via Conv2D on [B, C, 1, L]."""
        dt = x.dtype if dtype is None else dtype
        xc = self.cast(x, dt)
        src = self.store if store is None else store
        assert src is not None
        w_raw = (
            src.read_bf16_u16(f"{prefix}.weight")
            if dt == self.trt.bfloat16
            else (
                src.read_f16(f"{prefix}.weight")
                if dt == self.trt.float16
                else src.read_f32(f"{prefix}.weight")
            )
        )
        c_out, c_in, k = w_raw.shape
        w_2d = w_raw.reshape(c_out, c_in, 1, k)
        b_raw = None
        if src.has(f"{prefix}.bias"):
            b_raw = (
                src.read_bf16_u16(f"{prefix}.bias")
                if dt == self.trt.bfloat16
                else (
                    src.read_f16(f"{prefix}.bias")
                    if dt == self.trt.float16
                    else src.read_f32(f"{prefix}.bias")
                )
            )
        b_sz, _, length = (int(d) for d in xc.shape)
        x_2d = self.reshape(xc, (b_sz, c_in, 1, length))
        layer = self.net.add_convolution_nd(
            x_2d,
            c_out,
            (1, k),
            self.raw_weights(w_2d, dt),
            self.raw_weights(b_raw, dt) if b_raw is not None else self.trt.Weights(),
        )
        layer.stride_nd = (1, stride)
        layer.padding_nd = (0, padding)
        y_2d = layer.get_output(0)
        return self.reshape(y_2d, (b_sz, c_out, int(y_2d.shape[3])))

    def conv2d(
        self,
        x: trt.ITensor,
        weight_arr: np.ndarray,
        bias_arr: np.ndarray | None,
        *,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        dt = x.dtype if dtype is None else dtype
        xc = self.cast(x, dt)
        c_out, _, kh, kw = weight_arr.shape
        layer = self.net.add_convolution_nd(
            xc,
            c_out,
            (kh, kw),
            self.raw_weights(weight_arr, dt),
            self.raw_weights(bias_arr, dt) if bias_arr is not None else self.trt.Weights(),
        )
        layer.stride_nd = stride
        layer.padding_nd = padding
        return layer.get_output(0)

    def conv3d(
        self,
        x: trt.ITensor,
        weight_arr: np.ndarray,
        bias_arr: np.ndarray | None,
        *,
        stride: tuple[int, int, int] = (1, 1, 1),
        padding: tuple[int, int, int] = (0, 0, 0),
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        dt = x.dtype if dtype is None else dtype
        xc = self.cast(x, dt)
        c_out, _, kt, kh, kw = weight_arr.shape
        layer = self.net.add_convolution_nd(
            xc,
            c_out,
            (kt, kh, kw),
            self.raw_weights(weight_arr, dt),
            self.raw_weights(bias_arr, dt) if bias_arr is not None else self.trt.Weights(),
        )
        layer.stride_nd = stride
        layer.padding_nd = padding
        return layer.get_output(0)

    def build_to_stream(self, stream) -> int:
        config = self.builder.create_builder_config()
        config.builder_optimization_level = self.opt_level
        config.clear_flag(self.trt.BuilderFlag.TF32)
        if self.quant is not None:
            # Keep layer names in quantized plans so the FP8 kernels can be inspected.
            config.profiling_verbosity = self.trt.ProfilingVerbosity.DETAILED
        if self.workspace_bytes is not None and self.workspace_bytes > 0:
            config.set_memory_pool_limit(
                self.trt.MemoryPoolType.WORKSPACE, int(self.workspace_bytes)
            )
        writer = _StreamWriter(stream)
        ok = self.builder.build_serialized_network_to_stream(self.net, config, writer)
        if not ok or writer.bytes_written <= 0:
            raise RuntimeError("TensorRT failed to build serialized network")
        return writer.bytes_written
