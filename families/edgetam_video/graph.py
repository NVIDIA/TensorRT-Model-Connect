# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly-typed TensorRT graph builders for EdgeTAM video tracking."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import (
    MAX_OBJECT_POINTER_TOKENS,
    MAX_POINTS_PER_PROMPT,
    MAX_SPATIAL_MEMORY_FRAMES,
    EdgeTamVideoFamilyConfig,
)
from .weights import fuse_conv_bn

if TYPE_CHECKING:
    import tensorrt as trt
else:
    trt: Any = None


def _ensure_trt():
    global trt
    if trt is None:
        import tensorrt as _trt_mod

        trt = _trt_mod
    return trt


def sine_position_embedding_2d(
    num_pos_feats: int,
    height: int,
    width: int,
    *,
    normalize: bool = True,
    temperature: float = 10000.0,
) -> np.ndarray:
    not_mask = np.ones((1, height, width), dtype=np.float32)
    y_embed = np.cumsum(not_mask, axis=1, dtype=np.float32)
    x_embed = np.cumsum(not_mask, axis=2, dtype=np.float32)
    if normalize:
        eps = np.float32(1e-6)
        scale = np.float32(2.0 * math.pi)
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale

    dim_t = np.arange(num_pos_feats, dtype=np.float32)
    dim_t = np.float32(temperature) ** (
        np.float32(2.0) * np.floor_divide(dim_t, np.float32(2.0)) / np.float32(num_pos_feats)
    )
    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    pos_x = np.stack((np.sin(pos_x[:, :, :, 0::2]), np.cos(pos_x[:, :, :, 1::2])), axis=4).reshape(
        1, height, width, num_pos_feats
    )
    pos_y = np.stack((np.sin(pos_y[:, :, :, 0::2]), np.cos(pos_y[:, :, :, 1::2])), axis=4).reshape(
        1, height, width, num_pos_feats
    )
    pos = np.concatenate((pos_y, pos_x), axis=3).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(pos, dtype=np.float32)


def rope_2d_cos_sin(
    dim: int, end_x: int, end_y: int, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    freqs = np.float32(1.0) / (
        np.float32(theta) ** (np.arange(0, dim, 4, dtype=np.float32)[: dim // 4] / np.float32(dim))
    )
    flat = np.arange(end_x * end_y, dtype=np.int64)
    x_pos = (flat % end_x).astype(np.float32)
    y_pos = (flat // end_x).astype(np.float32)
    freqs_x = np.outer(x_pos, freqs).astype(np.float32)
    freqs_y = np.outer(y_pos, freqs).astype(np.float32)
    inv_freq = np.repeat(np.concatenate([freqs_x, freqs_y], axis=-1), 2, axis=-1)
    return (
        np.ascontiguousarray(np.cos(inv_freq), dtype=np.float32),
        np.ascontiguousarray(np.sin(inv_freq), dtype=np.float32),
    )


def image_wide_positional_embeddings(pos_embed_weight: np.ndarray, grid_size: int) -> np.ndarray:
    grid = np.ones((grid_size, grid_size), dtype=np.float32)
    y_embed = (np.cumsum(grid, axis=0, dtype=np.float32) - np.float32(0.5)) / np.float32(grid_size)
    x_embed = (np.cumsum(grid, axis=1, dtype=np.float32) - np.float32(0.5)) / np.float32(grid_size)
    coords = np.float32(2.0) * np.stack([x_embed, y_embed], axis=-1) - np.float32(1.0)
    with np.errstate(all="ignore"):
        proj = np.float32(2.0 * np.pi) * (coords @ pos_embed_weight.astype(np.float32))
        if not np.all(np.isfinite(proj)):
            raise ValueError(
                "edgetam_video shared_image_embedding.positional_embedding overflows float32 projection"
            )
        pe = np.concatenate([np.sin(proj), np.cos(proj)], axis=-1).transpose(2, 0, 1)[None, ...]
    if not np.all(np.isfinite(pe)):
        raise ValueError("edgetam_video image positional embeddings contain non-finite values")
    return np.ascontiguousarray(pe, dtype=np.float32)


def perceiver_output_pos_enc(cfg: EdgeTamVideoFamilyConfig) -> np.ndarray:
    parts: list[np.ndarray] = []
    if cfg.perceiver_num_latents > 0:
        parts.append(
            np.zeros((1, cfg.perceiver_num_latents, cfg.perceiver_hidden_size), dtype=np.float32)
        )
    if cfg.perceiver_num_latents_2d > 0:
        win = math.isqrt(cfg.perceiver_num_latents_2d)
        pe2d = sine_position_embedding_2d(cfg.perceiver_hidden_size // 2, win, win, normalize=True)
        pe2d = pe2d.transpose(0, 2, 3, 1).reshape(
            1, cfg.perceiver_num_latents_2d, cfg.perceiver_hidden_size
        )
        parts.append(pe2d)
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)


class GraphCtx:
    """Typed TensorRT helper keeping heavy convs/linears in compute_dtype and sensitive reductions/norms in FP32."""

    def __init__(self, network: trt.INetworkDefinition, precision: str) -> None:
        _ensure_trt()
        self.net = network
        self.precision = precision
        self.compute_dtype = trt.float16 if precision == "fp16" else trt.float32
        self.np_compute = np.float16 if precision == "fp16" else np.float32

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        layer = self.net.add_cast(tensor, dtype)
        return layer.get_output(0)

    def to_fp32(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.cast(tensor, trt.float32)

    def to_compute(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.cast(tensor, self.compute_dtype)

    def const_f32(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        arr = np.asarray(array, dtype=np.float32)
        if shape is not None:
            arr = arr.reshape(shape)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return self.net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def const_i32(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        arr = np.asarray(array, dtype=np.int32)
        if shape is not None:
            arr = arr.reshape(shape)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return self.net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def const_compute(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        arr32 = np.asarray(array, dtype=np.float32)
        if shape is not None:
            arr32 = arr32.reshape(shape)
        if self.precision == "fp16":
            with np.errstate(over="ignore", under="ignore"):
                arr16 = arr32.astype(np.float16)
            if not np.all(np.isfinite(arr16)):
                # Weight exceeds FP16 range: store in FP32 and cast or keep safe.
                raise ValueError("edgetam_video constant overflows float16")
            if not arr16.flags["C_CONTIGUOUS"]:
                arr16 = np.ascontiguousarray(arr16)
            return self.net.add_constant(arr16.shape, trt.Weights(arr16)).get_output(0)
        if not arr32.flags["C_CONTIGUOUS"]:
            arr32 = np.ascontiguousarray(arr32)
        return self.net.add_constant(arr32.shape, trt.Weights(arr32)).get_output(0)

    def elt(
        self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation, *, fp32: bool = True
    ) -> trt.ITensor:
        if fp32:
            a = self.to_fp32(a)
            b = self.to_fp32(b)
        else:
            a = self.to_compute(a)
            b = self.to_compute(b)
        return self.net.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.SUM, fp32=True)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.SUB, fp32=True)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.PROD, fp32=True)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.DIV, fp32=True)

    def act(self, x: trt.ITensor, kind: trt.ActivationType, *, fp32: bool = True) -> trt.ITensor:
        inp = self.to_fp32(x) if fp32 else self.to_compute(x)
        return self.net.add_activation(inp, kind).get_output(0)

    def gelu(self, x: trt.ITensor) -> trt.ITensor:
        return self.act(x, trt.ActivationType.GELU_ERF, fp32=True)

    def relu(self, x: trt.ITensor) -> trt.ITensor:
        return self.act(x, trt.ActivationType.RELU, fp32=True)

    def sigmoid(self, x: trt.ITensor) -> trt.ITensor:
        return self.act(x, trt.ActivationType.SIGMOID, fp32=True)

    def shuffle(
        self,
        x: trt.ITensor,
        *,
        first_transpose: tuple[int, ...] | None = None,
        reshape: tuple[int, ...] | None = None,
        second_transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        sh = self.net.add_shuffle(x)
        if first_transpose is not None:
            sh.first_transpose = trt.Permutation(first_transpose)
        if reshape is not None:
            sh.reshape_dims = trt.Dims(reshape)
        if second_transpose is not None:
            sh.second_transpose = trt.Permutation(second_transpose)
        return sh.get_output(0)

    @staticmethod
    def _prepare_fp16_weights(weight: np.ndarray, fan_in: int) -> tuple[np.ndarray, float] | None:
        """Scale weights by an exact power of two so |w16| in [1.0, 1024/fan_in]; return None if FP16 loses precision."""
        w32 = np.asarray(weight, dtype=np.float32)
        if not np.all(np.isfinite(w32)):
            return None
        w_max = float(np.max(np.abs(w32))) if w32.size else 0.0
        if w_max == 0.0:
            return np.zeros_like(w32, dtype=np.float16), 1.0
        w_bound = max(1024.0 / float(max(fan_in, 1)), 1.0)
        if float(fan_in) * w_bound > 1024.0:
            return None
        exp = math.ceil(math.log2(w_max / w_bound))
        if exp < -126 or exp > 126:
            return None
        w_scale = float(2.0**exp)
        with np.errstate(all="ignore"):
            scaled = w32 / np.float32(w_scale)
            w16 = np.ascontiguousarray(scaled.astype(np.float16))
            recon = w16.astype(np.float32) * np.float32(w_scale)
        if not np.all(np.isfinite(w16)) or not np.all(np.isfinite(recon)):
            return None
        nz = np.abs(w32) > 0.0
        if np.any(nz):
            # Require |w16[nz]| >= 1.0 so with |x_nz| >= 2^-4 every product term is an integer
            # multiple of 2^-24 (smallest binary16 subnormal) and cannot underflow FP16 output.
            if float(np.min(np.abs(w16[nz]).astype(np.float32))) < 1.0:
                return None
            rel_err = np.max(np.abs(recon[nz] - w32[nz]) / np.abs(w32[nz]))
            if not math.isfinite(float(rel_err)) or float(rel_err) > 1e-2:
                return None
        return w16, w_scale

    def _safe_activation_cond(self, xf: trt.ITensor) -> trt.ITensor:
        """Route activations with nonzero |xf| outside [2^-10, 16.0] to FP32 so FP16 Tensor Core ops never overflow to Inf or flush small inputs to zero before projection."""
        rank = len(xf.shape)
        all_axes = (1 << rank) - 1
        x_abs = self.net.add_unary(xf, trt.UnaryOperation.ABS).get_output(0)
        x_max = self.net.add_reduce(
            x_abs, trt.ReduceOperation.MAX, all_axes, keep_dims=False
        ).get_output(0)
        hi_bound = self.net.add_constant(
            (), trt.Weights(np.array(16.0, dtype=np.float32))
        ).get_output(0)
        gt_hi = self.net.add_elementwise(
            x_max, hi_bound, trt.ElementWiseOperation.GREATER
        ).get_output(0)
        max_ok = self.net.add_unary(gt_hi, trt.UnaryOperation.NOT).get_output(0)

        zero_nd = self.const_f32(np.array(0.0, dtype=np.float32), (1,) * rank)
        hi_nd = self.const_f32(np.array(16.0, dtype=np.float32), (1,) * rank)
        is_nz = self.net.add_elementwise(
            x_abs, zero_nd, trt.ElementWiseOperation.GREATER
        ).get_output(0)
        nz_or_hi = self.net.add_select(is_nz, x_abs, hi_nd).get_output(0)
        nz_min = self.net.add_reduce(
            nz_or_hi, trt.ReduceOperation.MIN, all_axes, keep_dims=False
        ).get_output(0)
        dyn_scale = self.net.add_constant(
            (), trt.Weights(np.array(float(2.0**18), dtype=np.float32))
        ).get_output(0)
        nz_scaled = self.net.add_elementwise(
            nz_min, dyn_scale, trt.ElementWiseOperation.PROD
        ).get_output(0)
        gt_dyn = self.net.add_elementwise(
            x_max, nz_scaled, trt.ElementWiseOperation.GREATER
        ).get_output(0)
        min_ok = self.net.add_unary(gt_dyn, trt.UnaryOperation.NOT).get_output(0)
        fp16_min_normal = self.net.add_constant(
            (), trt.Weights(np.array(float(2.0**-4), dtype=np.float32))
        ).get_output(0)
        lt_norm = self.net.add_elementwise(
            nz_min, fp16_min_normal, trt.ElementWiseOperation.LESS
        ).get_output(0)
        abs_min_ok = self.net.add_unary(lt_norm, trt.UnaryOperation.NOT).get_output(0)
        both_rel = self.net.add_elementwise(
            max_ok, min_ok, trt.ElementWiseOperation.AND
        ).get_output(0)
        return self.net.add_elementwise(
            both_rel, abs_min_ok, trt.ElementWiseOperation.AND
        ).get_output(0)

    def conv2d(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        fp32: bool = False,
    ) -> trt.ITensor:
        out_ch, in_per_grp, kh, kw = weight.shape
        # Depthwise convolutions (groups > 1) stay in FP32 to avoid 40 serial FP16 truncations
        # along the RepViT residual highway; eligible dense convs/linears run in FP16 with an
        # input-range FP32 fallback when activations exceed the safe FP16 dynamic range.
        prep = (
            None
            if (fp32 or self.precision == "fp32" or groups > 1)
            else self._prepare_fp16_weights(weight, in_per_grp * kh * kw)
        )
        w32 = trt.Weights(np.ascontiguousarray(weight, dtype=np.float32))
        if prep is None:
            inp = self.to_fp32(x)
            b = (
                trt.Weights(np.ascontiguousarray(bias, dtype=np.float32))
                if bias is not None
                else trt.Weights()
            )
            layer = self.net.add_convolution_nd(inp, out_ch, (kh, kw), w32, b)
            layer.stride_nd = (stride, stride)
            layer.padding_nd = (padding, padding)
            layer.num_groups = groups
            return layer.get_output(0)

        w16, w_scale = prep
        xf = self.to_fp32(x)
        ifc = self.net.add_if_conditional()
        ifc.set_condition(self._safe_activation_cond(xf))
        br_in = ifc.add_input(xf).get_output(0)

        l16 = self.net.add_convolution_nd(
            self.to_compute(br_in), out_ch, (kh, kw), trt.Weights(w16), trt.Weights()
        )
        l16.stride_nd = (stride, stride)
        l16.padding_nd = (padding, padding)
        l16.num_groups = groups
        t_out = self.to_fp32(l16.get_output(0))
        if w_scale != 1.0:
            t_out = self.mul(
                t_out, self.const_f32(np.array(w_scale, dtype=np.float32), (1, 1, 1, 1))
            )

        l32 = self.net.add_convolution_nd(br_in, out_ch, (kh, kw), w32, trt.Weights())
        l32.stride_nd = (stride, stride)
        l32.padding_nd = (padding, padding)
        l32.num_groups = groups
        f_out = l32.get_output(0)

        out = ifc.add_output(t_out, f_out).get_output(0)
        if bias is not None:
            out = self.add(out, self.const_f32(bias, (1, out_ch, 1, 1)))
        return out

    def deconv2d(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        stride: int = 2,
        fp32: bool = False,
    ) -> trt.ITensor:
        in_ch, out_ch, kh, kw = weight.shape
        prep = (
            None
            if (fp32 or self.precision == "fp32")
            else self._prepare_fp16_weights(weight, in_ch)
        )
        w32 = trt.Weights(np.ascontiguousarray(weight, dtype=np.float32))
        if prep is None:
            inp = self.to_fp32(x)
            b = trt.Weights(np.ascontiguousarray(bias, dtype=np.float32))
            layer = self.net.add_deconvolution_nd(inp, out_ch, (kh, kw), w32, b)
            layer.stride_nd = (stride, stride)
            return layer.get_output(0)

        w16, w_scale = prep
        xf = self.to_fp32(x)
        ifc = self.net.add_if_conditional()
        ifc.set_condition(self._safe_activation_cond(xf))
        br_in = ifc.add_input(xf).get_output(0)

        l16 = self.net.add_deconvolution_nd(
            self.to_compute(br_in), out_ch, (kh, kw), trt.Weights(w16), trt.Weights()
        )
        l16.stride_nd = (stride, stride)
        t_out = self.to_fp32(l16.get_output(0))
        if w_scale != 1.0:
            t_out = self.mul(
                t_out, self.const_f32(np.array(w_scale, dtype=np.float32), (1, 1, 1, 1))
            )

        l32 = self.net.add_deconvolution_nd(br_in, out_ch, (kh, kw), w32, trt.Weights())
        l32.stride_nd = (stride, stride)
        f_out = l32.get_output(0)

        out = ifc.add_output(t_out, f_out).get_output(0)
        return self.add(out, self.const_f32(bias, (1, out_ch, 1, 1)))

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        fp32: bool = False,
    ) -> trt.ITensor:
        rank = len(x.shape)
        assert rank >= 2
        prep = (
            None
            if (fp32 or self.precision == "fp32")
            else self._prepare_fp16_weights(weight, int(weight.shape[1]))
        )
        w32_shape = (1,) * (rank - 2) + (weight.shape[1], weight.shape[0])
        if prep is None:
            inp = self.to_fp32(x)
            w_t32 = self.const_f32(weight.T, w32_shape)
            out = self.net.add_matrix_multiply(
                inp, trt.MatrixOperation.NONE, w_t32, trt.MatrixOperation.NONE
            ).get_output(0)
        else:
            w16, w_scale = prep
            xf = self.to_fp32(x)
            ifc = self.net.add_if_conditional()
            ifc.set_condition(self._safe_activation_cond(xf))
            br_in = ifc.add_input(xf).get_output(0)

            w_t_arr = np.ascontiguousarray(w16.T).reshape(w32_shape)
            w_t16 = self.net.add_constant(w_t_arr.shape, trt.Weights(w_t_arr)).get_output(0)
            t_out = self.to_fp32(
                self.net.add_matrix_multiply(
                    self.to_compute(br_in),
                    trt.MatrixOperation.NONE,
                    w_t16,
                    trt.MatrixOperation.NONE,
                ).get_output(0)
            )
            if w_scale != 1.0:
                t_out = self.mul(
                    t_out, self.const_f32(np.array(w_scale, dtype=np.float32), (1,) * rank)
                )

            w_t32 = self.const_f32(weight.T, w32_shape)
            f_out = self.net.add_matrix_multiply(
                br_in, trt.MatrixOperation.NONE, w_t32, trt.MatrixOperation.NONE
            ).get_output(0)

            out = ifc.add_output(t_out, f_out).get_output(0)
        if bias is not None:
            b = self.const_f32(bias, (1,) * (rank - 1) + (bias.shape[0],))
            out = self.add(out, b)
        return out

    def layer_norm(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        axis: int = -1,
        eps: float = 1e-6,
    ) -> trt.ITensor:
        rank = len(x.shape)
        norm_axis = axis if axis >= 0 else rank + axis
        mask = 1 << norm_axis
        xf = self.to_fp32(x)
        x_abs = self.net.add_unary(xf, trt.UnaryOperation.ABS).get_output(0)
        x_max = self.net.add_reduce(
            x_abs, trt.ReduceOperation.MAX, mask, keep_dims=True
        ).get_output(0)
        scale = self.elt(
            self.mul(x_max, self.const_f32(np.array(1.0 / 1024.0, dtype=np.float32), (1,) * rank)),
            self.const_f32(np.array(1.0, dtype=np.float32), (1,) * rank),
            trt.ElementWiseOperation.MAX,
            fp32=True,
        )
        xs = self.div(xf, scale)
        mean = self.net.add_reduce(xs, trt.ReduceOperation.AVG, mask, keep_dims=True).get_output(0)
        diff = self.sub(xs, mean)
        sq = self.mul(diff, diff)
        var = self.net.add_reduce(sq, trt.ReduceOperation.AVG, mask, keep_dims=True).get_output(0)
        eps_raw = self.div(
            self.div(self.const_f32(np.array(eps, dtype=np.float32), (1,) * rank), scale), scale
        )
        eps_c = self.elt(
            eps_raw,
            self.const_f32(np.array(1.0e-30, dtype=np.float32), (1,) * rank),
            trt.ElementWiseOperation.MAX,
            fp32=True,
        )
        denom = self.net.add_unary(self.add(var, eps_c), trt.UnaryOperation.SQRT).get_output(0)
        normed = self.div(diff, denom)
        w_shape = [1] * rank
        w_shape[norm_axis] = weight.shape[0]
        w_c = self.const_f32(weight, tuple(w_shape))
        b_c = self.const_f32(bias, tuple(w_shape))
        return self.add(self.mul(normed, w_c), b_c)

    def ffn(
        self,
        x: trt.ITensor,
        weights: dict[str, np.ndarray],
        prefix: str,
        num_layers: int,
        *,
        act: str = "relu",
        sigmoid_output: bool = False,
        fp32: bool = False,
    ) -> trt.ITensor:
        act_fn = self.relu if act == "relu" else self.gelu
        h = self.linear(
            x, weights[f"{prefix}.proj_in.weight"], weights[f"{prefix}.proj_in.bias"], fp32=fp32
        )
        h = act_fn(h)
        for idx in range(num_layers - 2):
            h = self.linear(
                h,
                weights[f"{prefix}.layers.{idx}.weight"],
                weights[f"{prefix}.layers.{idx}.bias"],
                fp32=fp32,
            )
            h = act_fn(h)
        h = self.linear(
            h,
            weights[f"{prefix}.proj_out.weight"],
            weights[f"{prefix}.proj_out.bias"],
            fp32=fp32,
        )
        if sigmoid_output:
            h = self.sigmoid(h)
        return h

    def attention_mha_fp32(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        head_dim: int,
        *,
        attn_mask: trt.ITensor | None = None,
    ) -> trt.ITensor:
        qf = self.to_fp32(q)
        kf = self.to_fp32(k)
        vf = self.to_fp32(v)
        # Scale both Q (per query row) and K (global scalar across keys) before Q@K^T, subtract the
        # row maximum in the scaled domain so tied extreme keys produce 0.0 (never Inf - Inf), and
        # restore the row/key scales in two clamped negative-domain steps before softmax.
        rank = len(qf.shape)
        one_nd = self.const_f32(np.array(1.0, dtype=np.float32), (1,) * rank)
        inv_1024 = self.const_f32(np.array(1.0 / 1024.0, dtype=np.float32), (1,) * rank)
        q_abs = self.net.add_unary(qf, trt.UnaryOperation.ABS).get_output(0)
        q_max = self.net.add_reduce(
            q_abs, trt.ReduceOperation.MAX, 1 << (rank - 1), keep_dims=True
        ).get_output(0)
        q_row_scale = self.elt(
            self.mul(q_max, inv_1024), one_nd, trt.ElementWiseOperation.MAX, fp32=True
        )

        k_abs = self.net.add_unary(kf, trt.UnaryOperation.ABS).get_output(0)
        k_max = self.net.add_reduce(
            k_abs, trt.ReduceOperation.MAX, 1 << (rank - 1), keep_dims=True
        ).get_output(0)
        k_row_scale = self.elt(
            self.mul(k_max, inv_1024), one_nd, trt.ElementWiseOperation.MAX, fp32=True
        )

        q_scale = self.const_f32(np.array(head_dim**-0.5, dtype=np.float32), (1,) * rank)
        q_safe = self.div(self.mul(qf, q_scale), q_row_scale)
        k_safe = self.div(kf, k_row_scale)
        s_pair = self.net.add_matrix_multiply(
            q_safe, trt.MatrixOperation.NONE, k_safe, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        s_rank = len(s_pair.shape)
        zero_c = self.const_f32(np.array(0.0, dtype=np.float32), (1,) * s_rank)
        one_s = self.const_f32(np.array(1.0, dtype=np.float32), (1,) * s_rank)
        zero_s = self.mul(s_pair, zero_c)
        # Transpose k_row_scale [..., K, 1] -> [..., 1, K] and ignore keys whose dot product is 0.
        perm_k = list(range(s_rank))
        perm_k[-2], perm_k[-1] = perm_k[-1], perm_k[-2]
        k_scale_t = self.shuffle(k_row_scale, first_transpose=tuple(perm_k))
        is_nz_s = self.net.add_elementwise(
            self.net.add_unary(s_pair, trt.UnaryOperation.ABS).get_output(0),
            zero_c,
            trt.ElementWiseOperation.GREATER,
        ).get_output(0)
        eff_k_scale = self.net.add_select(
            is_nz_s, self.add(k_scale_t, zero_s), self.add(one_s, zero_s)
        ).get_output(0)
        row_k_max = self.net.add_reduce(
            eff_k_scale, trt.ReduceOperation.MAX, 1 << (s_rank - 1), keep_dims=True
        ).get_output(0)
        s_scaled = self.mul(s_pair, self.div(eff_k_scale, row_k_max))
        if attn_mask is not None:
            mf = self.to_fp32(attn_mask)
            mask_thr = self.const_f32(np.array(-1.0e4, dtype=np.float32), (1,) * s_rank)
            mask_neg = self.const_f32(np.array(-1.0e30, dtype=np.float32), (1,) * s_rank)
            mf_bcast = self.add(mf, zero_s)
            is_masked = self.net.add_elementwise(
                mf_bcast, mask_thr, trt.ElementWiseOperation.LESS
            ).get_output(0)
            s_scaled = self.net.add_select(
                is_masked, self.add(mask_neg, zero_s), s_scaled
            ).get_output(0)
        row_max = self.net.add_reduce(
            s_scaled, trt.ReduceOperation.MAX, 1 << (s_rank - 1), keep_dims=True
        ).get_output(0)
        centered = self.sub(s_scaled, row_max)
        neg_cap = self.const_f32(np.array(-128.0, dtype=np.float32), (1,) * s_rank)
        scores = self.elt(
            self.mul(centered, q_row_scale), neg_cap, trt.ElementWiseOperation.MAX, fp32=True
        )
        scores = self.elt(
            self.mul(scores, row_k_max), neg_cap, trt.ElementWiseOperation.MAX, fp32=True
        )
        if attn_mask is not None:
            scores = self.add(scores, self.to_fp32(attn_mask))
        sm = self.net.add_softmax(scores)
        sm.axes = 1 << (s_rank - 1)
        probs = sm.get_output(0)
        return self.net.add_matrix_multiply(
            probs, trt.MatrixOperation.NONE, vf, trt.MatrixOperation.NONE
        ).get_output(0)


def _conv_norm(
    g: GraphCtx,
    x: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    *,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
) -> trt.ITensor:
    w, b = fuse_conv_bn(
        weights[f"{prefix}.c.weight"],
        weights[f"{prefix}.bn.weight"],
        weights[f"{prefix}.bn.bias"],
        weights[f"{prefix}.bn.running_mean"],
        weights[f"{prefix}.bn.running_var"],
    )
    return g.conv2d(x, w, b, stride=stride, padding=padding, groups=groups)


def _repvit_block(
    g: GraphCtx,
    x: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    dim: int,
    *,
    use_se: bool,
    legacy: bool,
) -> trt.ITensor:
    c3 = _conv_norm(g, x, weights, f"{prefix}.token_mixer.conv", stride=1, padding=1, groups=dim)
    if legacy:
        c1 = _conv_norm(
            g, x, weights, f"{prefix}.token_mixer.conv1", stride=1, padding=0, groups=dim
        )
        tm = g.add(g.add(c3, c1), x)
    else:
        c1 = g.conv2d(
            x,
            weights[f"{prefix}.token_mixer.conv1.weight"],
            weights[f"{prefix}.token_mixer.conv1.bias"],
            stride=1,
            padding=0,
            groups=dim,
        )
        summed = g.add(g.add(c3, c1), x)
        bn_w = weights[f"{prefix}.token_mixer.bn.weight"]
        bn_b = weights[f"{prefix}.token_mixer.bn.bias"]
        bn_m = weights[f"{prefix}.token_mixer.bn.running_mean"]
        bn_v = weights[f"{prefix}.token_mixer.bn.running_var"]
        with np.errstate(over="ignore", under="ignore"):
            scale_d = bn_w.astype(np.float64) / np.sqrt(bn_v.astype(np.float64) + 1e-5)
            shift_d = bn_b.astype(np.float64) - bn_m.astype(np.float64) * scale_d
            scale = scale_d.astype(np.float32)
            shift = shift_d.astype(np.float32)
        if not (np.all(np.isfinite(scale)) and np.all(np.isfinite(shift))):
            raise ValueError(
                "edgetam_video non-legacy RepViT BatchNorm coefficients overflow float32"
            )
        tm = g.add(
            g.mul(summed, g.const_f32(scale, (1, dim, 1, 1))),
            g.const_f32(shift, (1, dim, 1, 1)),
        )

    if use_se:
        # Spatial global average pool over H*W (up to 65,536 elements) in FP32 to prevent FP16 sum overflow.
        tm_f32 = g.to_fp32(tm)
        pooled = g.net.add_reduce(
            tm_f32, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), keep_dims=True
        ).get_output(0)
        se = g.conv2d(
            pooled,
            weights[f"{prefix}.se.fc1.weight"],
            weights[f"{prefix}.se.fc1.bias"],
            fp32=True,
        )
        se = g.relu(se)
        se = g.conv2d(
            se,
            weights[f"{prefix}.se.fc2.weight"],
            weights[f"{prefix}.se.fc2.bias"],
            fp32=True,
        )
        tm = g.mul(tm_f32, g.sigmoid(se))

    mlp = _conv_norm(g, tm, weights, f"{prefix}.channel_mixer.conv1")
    mlp = g.gelu(mlp)
    mlp = _conv_norm(g, mlp, weights, f"{prefix}.channel_mixer.conv2")
    return g.add(tm, mlp)


def populate_vision_encoder(
    network: trt.INetworkDefinition,
    weights: dict[str, np.ndarray],
    cfg: EdgeTamVideoFamilyConfig,
    *,
    precision: str,
) -> None:
    g = GraphCtx(network, precision)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, cfg.image_size, cfg.image_size))

    bb = "vision_encoder.backbone.timm_model"
    x = _conv_norm(g, pixels, weights, f"{bb}.stem.conv1", stride=2, padding=1)
    x = g.gelu(x)
    x = _conv_norm(g, x, weights, f"{bb}.stem.conv2", stride=2, padding=1)

    stage_outs: list[trt.ITensor] = []
    in_dim = cfg.backbone_embed_dims[0]
    for stage_idx, (out_dim, depth) in enumerate(zip(cfg.backbone_embed_dims, cfg.backbone_depths)):
        sp = f"{bb}.stages_{stage_idx}"
        if stage_idx != 0:
            dp = f"{sp}.downsample"
            x = _repvit_block(
                g, x, weights, f"{dp}.pre_block", in_dim, use_se=False, legacy=cfg.backbone_legacy
            )
            x = _conv_norm(
                g, x, weights, f"{dp}.spatial_downsample", stride=2, padding=1, groups=in_dim
            )
            x = _conv_norm(g, x, weights, f"{dp}.channel_downsample", stride=1, padding=0)
            ffn = _conv_norm(g, x, weights, f"{dp}.ffn.conv1")
            ffn = g.gelu(ffn)
            ffn = _conv_norm(g, ffn, weights, f"{dp}.ffn.conv2")
            x = g.add(x, ffn)
        use_se = True
        for blk_idx in range(depth):
            x = _repvit_block(
                g,
                x,
                weights,
                f"{sp}.blocks.{blk_idx}",
                out_dim,
                use_se=use_se,
                legacy=cfg.backbone_legacy,
            )
            use_se = not use_se
        stage_outs.append(x)
        in_dim = out_dim

    fpn_states: list[trt.ITensor] = []
    n = len(cfg.backbone_channel_list) - 1
    prev: trt.ITensor | None = None
    for i in range(n, -1, -1):
        conv_idx = n - i
        lateral = g.conv2d(
            stage_outs[i],
            weights[f"vision_encoder.neck.convs.{conv_idx}.weight"],
            weights[f"vision_encoder.neck.convs.{conv_idx}.bias"],
            stride=cfg.fpn_stride,
            padding=cfg.fpn_padding,
            fp32=True,
        )
        if i not in cfg.fpn_top_down_levels or i == n:
            prev = lateral
        else:
            assert prev is not None
            prev_f32 = g.to_fp32(prev)
            resize = network.add_resize(prev_f32)
            resize.resize_mode = trt.InterpolationMode.NEAREST
            h_lat, w_lat = int(lateral.shape[2]), int(lateral.shape[3])
            resize.shape = (1, cfg.fpn_hidden_size, h_lat, w_lat)
            prev = g.add(lateral, resize.get_output(0))
        fpn_states.append(prev)

    selected = fpn_states[-cfg.num_feature_levels :][::-1]
    feat_s0 = g.to_fp32(
        g.conv2d(
            selected[0],
            weights["mask_decoder.conv_s0.weight"],
            weights["mask_decoder.conv_s0.bias"],
            fp32=True,
        )
    )
    feat_s1 = g.to_fp32(
        g.conv2d(
            selected[1],
            weights["mask_decoder.conv_s1.weight"],
            weights["mask_decoder.conv_s1.bias"],
            fp32=True,
        )
    )
    vision_feats = g.to_fp32(selected[2])

    feat_s0.name = "feat_s0"
    feat_s1.name = "feat_s1"
    vision_feats.name = "vision_feats"
    network.mark_output(feat_s0)
    network.mark_output(feat_s1)
    network.mark_output(vision_feats)


def _rotate_pairwise(g: GraphCtx, x: trt.ITensor, num_heads: int, head_dim: int) -> trt.ITensor:
    # x: [1, num_heads, L, head_dim] in FP32
    paired = g.shuffle(x, reshape=(1, num_heads, -1, head_dim // 2, 2))
    # Gather axis 4 indices [1, 0] and multiply by [-1, 1] — works cleanly on dynamic L without dynamic slice!
    perm_idx = g.const_i32(np.array([1, 0], dtype=np.int32), (2,))
    swapped = g.net.add_gather(paired, perm_idx, 4).get_output(0)
    signs = g.const_f32(np.array([-1.0, 1.0], dtype=np.float32), (1, 1, 1, 1, 2))
    rotated = g.mul(swapped, signs)
    return g.shuffle(rotated, reshape=(1, num_heads, -1, head_dim))


def _apply_rope(
    g: GraphCtx,
    x: trt.ITensor,
    cos_t: trt.ITensor,
    sin_t: trt.ITensor,
    num_heads: int,
    head_dim: int,
) -> trt.ITensor:
    xf = g.to_fp32(x)
    rot = _rotate_pairwise(g, xf, num_heads, head_dim)
    return g.add(g.mul(xf, cos_t), g.mul(rot, sin_t))


def populate_memory_attention(
    network: trt.INetworkDefinition,
    weights: dict[str, np.ndarray],
    cfg: EdgeTamVideoFamilyConfig,
    *,
    precision: str,
    profile: trt.IOptimizationProfile | None = None,
) -> None:
    g = GraphCtx(network, precision)
    feat_h, feat_w = cfg.backbone_feature_sizes[-1]
    seq_q = feat_h * feat_w
    hidden = cfg.memory_attention_hidden_size
    mem_dim = cfg.memory_encoder_output_channels
    tok_per_mem = cfg.spatial_memory_tokens_per_frame
    lat_1d = cfg.perceiver_num_latents
    lat_2d = cfg.perceiver_num_latents_2d

    vision_feats = network.add_input("vision_feats", trt.float32, (1, hidden, feat_h, feat_w))
    spatial_mem = network.add_input("spatial_mem", trt.float32, (1, -1, tok_per_mem, mem_dim))
    spatial_mem_pos = network.add_input(
        "spatial_mem_pos", trt.float32, (1, -1, tok_per_mem, mem_dim)
    )
    obj_ptr = network.add_input("obj_ptr", trt.float32, (1, -1, mem_dim))
    obj_ptr_pos = network.add_input("obj_ptr_pos", trt.float32, (1, -1, mem_dim))
    obj_ptr_mask = network.add_input("obj_ptr_mask", trt.float32, (1, 1, 1, -1))

    if profile is not None:
        profile.set_shape(
            "vision_feats",
            (1, hidden, feat_h, feat_w),
            (1, hidden, feat_h, feat_w),
            (1, hidden, feat_h, feat_w),
        )
        for name in ("spatial_mem", "spatial_mem_pos"):
            profile.set_shape(
                name,
                (1, 1, tok_per_mem, mem_dim),
                (1, min(8, MAX_SPATIAL_MEMORY_FRAMES), tok_per_mem, mem_dim),
                (1, MAX_SPATIAL_MEMORY_FRAMES, tok_per_mem, mem_dim),
            )
        for name in ("obj_ptr", "obj_ptr_pos"):
            profile.set_shape(
                name,
                (1, 1, mem_dim),
                (1, min(16, MAX_OBJECT_POINTER_TOKENS), mem_dim),
                (1, MAX_OBJECT_POINTER_TOKENS, mem_dim),
            )
        profile.set_shape(
            "obj_ptr_mask",
            (1, 1, 1, 1),
            (1, 1, 1, min(16, MAX_OBJECT_POINTER_TOKENS)),
            (1, 1, 1, MAX_OBJECT_POINTER_TOKENS),
        )

    pos_2d = sine_position_embedding_2d(hidden // 2, feat_h, feat_w, normalize=True)
    scaled_pos = (np.float32(0.1) * pos_2d).reshape(1, hidden, seq_q).transpose(0, 2, 1)
    queries = g.shuffle(vision_feats, reshape=(1, hidden, seq_q), second_transpose=(0, 2, 1))
    queries = g.add(queries, g.const_f32(scaled_pos, (1, seq_q, hidden)))

    num_heads = cfg.memory_attention_num_attention_heads
    internal_dim = hidden // cfg.memory_attention_downsample_rate
    head_dim = internal_dim // num_heads

    cos_q, sin_q = rope_2d_cos_sin(
        head_dim,
        cfg.memory_attention_rope_feat_sizes[0],
        cfg.memory_attention_rope_feat_sizes[1],
        cfg.memory_attention_rope_theta,
    )
    cos_q_t = g.const_f32(cos_q, (1, 1, seq_q, head_dim))
    sin_q_t = g.const_f32(sin_q, (1, 1, seq_q, head_dim))

    cos_k_5d = None
    sin_k_5d = None
    if lat_2d > 0:
        cos_k, sin_k = rope_2d_cos_sin(
            head_dim,
            cfg.memory_attention_rope_k_sizes[0],
            cfg.memory_attention_rope_k_sizes[1],
            cfg.memory_attention_rope_theta,
        )
        cos_k_5d = g.const_f32(cos_k, (1, 1, 1, lat_2d, head_dim))
        sin_k_5d = g.const_f32(sin_k, (1, 1, 1, lat_2d, head_dim))

    # Build additive mask [1, 1, 1, M*tok_per_mem + P]: 0.0 on spatial_mem, obj_ptr_mask on obj_ptr.
    sm_flat = g.shuffle(spatial_mem, reshape=(1, -1, mem_dim))
    sm_zeros = g.mul(
        g.net.add_reduce(
            g.to_fp32(sm_flat), trt.ReduceOperation.AVG, 1 << 2, keep_dims=False
        ).get_output(0),
        g.const_f32(np.array(0.0, dtype=np.float32), (1, 1)),
    )
    sm_zeros_4d = g.shuffle(sm_zeros, reshape=(1, 1, 1, -1))
    cross_mask = g.net.add_concatenation([sm_zeros_4d, g.to_fp32(obj_ptr_mask)])
    cross_mask.axis = 3
    cross_mask_t = cross_mask.get_output(0)

    sm_key_in = g.add(spatial_mem, spatial_mem_pos)
    ptr_key_in = g.add(obj_ptr, obj_ptr_pos)

    idx_temporal = (
        g.const_i32(np.arange(0, lat_1d, dtype=np.int32), (lat_1d,)) if lat_1d > 0 else None
    )
    idx_spatial = (
        g.const_i32(np.arange(lat_1d, lat_1d + lat_2d, dtype=np.int32), (lat_2d,))
        if (lat_1d > 0 and lat_2d > 0)
        else None
    )

    for layer_idx in range(cfg.memory_attention_num_layers):
        lp = f"memory_attention.layers.{layer_idx}"
        q_ln = g.layer_norm(
            queries,
            weights[f"{lp}.layer_norm1.weight"],
            weights[f"{lp}.layer_norm1.bias"],
            eps=1e-5,
        )
        sq = g.linear(
            q_ln, weights[f"{lp}.self_attn.q_proj.weight"], weights[f"{lp}.self_attn.q_proj.bias"]
        )
        sk = g.linear(
            q_ln, weights[f"{lp}.self_attn.k_proj.weight"], weights[f"{lp}.self_attn.k_proj.bias"]
        )
        sv = g.linear(
            q_ln, weights[f"{lp}.self_attn.v_proj.weight"], weights[f"{lp}.self_attn.v_proj.bias"]
        )
        sq = g.shuffle(sq, reshape=(1, seq_q, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
        sk = g.shuffle(sk, reshape=(1, seq_q, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
        sv = g.shuffle(sv, reshape=(1, seq_q, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
        sq = _apply_rope(g, sq, cos_q_t, sin_q_t, num_heads, head_dim)
        sk = _apply_rope(g, sk, cos_q_t, sin_q_t, num_heads, head_dim)
        sa_out = g.attention_mha_fp32(sq, sk, sv, head_dim)
        sa_out = g.shuffle(sa_out, first_transpose=(0, 2, 1, 3), reshape=(1, seq_q, internal_dim))
        sa_out = g.linear(
            sa_out, weights[f"{lp}.self_attn.o_proj.weight"], weights[f"{lp}.self_attn.o_proj.bias"]
        )
        queries = g.add(queries, sa_out)

        q_ln2 = g.layer_norm(
            queries,
            weights[f"{lp}.layer_norm2.weight"],
            weights[f"{lp}.layer_norm2.bias"],
            eps=1e-5,
        )
        cq = g.linear(
            q_ln2,
            weights[f"{lp}.cross_attn_image.q_proj.weight"],
            weights[f"{lp}.cross_attn_image.q_proj.bias"],
        )
        cq = g.shuffle(cq, reshape=(1, seq_q, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
        cq = _apply_rope(g, cq, cos_q_t, sin_q_t, num_heads, head_dim)

        ck_sm = g.linear(
            sm_key_in,
            weights[f"{lp}.cross_attn_image.k_proj.weight"],
            weights[f"{lp}.cross_attn_image.k_proj.bias"],
        )
        # ck_sm: [1, M, tok_per_mem, internal_dim] -> [1, num_heads, M, tok_per_mem, head_dim]
        ck_sm_5d = g.shuffle(
            ck_sm,
            reshape=(1, -1, tok_per_mem, num_heads, head_dim),
            second_transpose=(0, 3, 1, 2, 4),
        )
        if lat_2d > 0:
            assert cos_k_5d is not None and sin_k_5d is not None
            ck_spat = (
                g.net.add_gather(ck_sm_5d, idx_spatial, 3).get_output(0)
                if idx_spatial is not None
                else ck_sm_5d
            )
            ck_spat_f32 = g.to_fp32(ck_spat)
            ck_spat_paired = g.shuffle(
                ck_spat_f32, reshape=(1, num_heads, -1, lat_2d, head_dim // 2, 2)
            )
            perm_idx = g.const_i32(np.array([1, 0], dtype=np.int32), (2,))
            ck_spat_swap = g.net.add_gather(ck_spat_paired, perm_idx, 5).get_output(0)
            ck_spat_rot = g.mul(
                ck_spat_swap,
                g.const_f32(np.array([-1.0, 1.0], dtype=np.float32), (1, 1, 1, 1, 1, 2)),
            )
            ck_spat_rot = g.shuffle(ck_spat_rot, reshape=(1, num_heads, -1, lat_2d, head_dim))
            ck_spat_rope = g.add(g.mul(ck_spat_f32, cos_k_5d), g.mul(ck_spat_rot, sin_k_5d))
            if idx_temporal is not None:
                ck_temp = g.net.add_gather(ck_sm_5d, idx_temporal, 3).get_output(0)
                ck_sm_cat = g.net.add_concatenation([g.to_fp32(ck_temp), ck_spat_rope])
                ck_sm_cat.axis = 3
                ck_sm_5d_out = ck_sm_cat.get_output(0)
            else:
                ck_sm_5d_out = ck_spat_rope
            ck_sm_flat = g.shuffle(ck_sm_5d_out, reshape=(1, num_heads, -1, head_dim))
        else:
            ck_sm_flat = g.shuffle(g.to_fp32(ck_sm_5d), reshape=(1, num_heads, -1, head_dim))

        ck_ptr = g.linear(
            ptr_key_in,
            weights[f"{lp}.cross_attn_image.k_proj.weight"],
            weights[f"{lp}.cross_attn_image.k_proj.bias"],
        )
        ck_ptr = g.shuffle(
            g.to_fp32(ck_ptr), reshape=(1, -1, num_heads, head_dim), second_transpose=(0, 2, 1, 3)
        )
        ck_all = g.net.add_concatenation([ck_sm_flat, ck_ptr])
        ck_all.axis = 2
        ck = ck_all.get_output(0)

        cv_all_in = g.net.add_concatenation([sm_flat, obj_ptr])
        cv_all_in.axis = 1
        cv = g.linear(
            cv_all_in.get_output(0),
            weights[f"{lp}.cross_attn_image.v_proj.weight"],
            weights[f"{lp}.cross_attn_image.v_proj.bias"],
        )
        cv = g.shuffle(cv, reshape=(1, -1, num_heads, head_dim), second_transpose=(0, 2, 1, 3))

        ca_out = g.attention_mha_fp32(cq, ck, cv, head_dim, attn_mask=cross_mask_t)
        ca_out = g.shuffle(ca_out, first_transpose=(0, 2, 1, 3), reshape=(1, seq_q, internal_dim))
        ca_out = g.linear(
            ca_out,
            weights[f"{lp}.cross_attn_image.o_proj.weight"],
            weights[f"{lp}.cross_attn_image.o_proj.bias"],
        )
        queries = g.add(queries, ca_out)

        q_ln3 = g.layer_norm(
            queries,
            weights[f"{lp}.layer_norm3.weight"],
            weights[f"{lp}.layer_norm3.bias"],
            eps=1e-5,
        )
        mlp_up = g.linear(
            q_ln3, weights[f"{lp}.mlp.up_proj.weight"], weights[f"{lp}.mlp.up_proj.bias"]
        )
        mlp_act = (
            g.relu(mlp_up) if cfg.memory_attention_mlp_hidden_act == "relu" else g.gelu(mlp_up)
        )
        mlp_down = g.linear(
            mlp_act, weights[f"{lp}.mlp.down_proj.weight"], weights[f"{lp}.mlp.down_proj.bias"]
        )
        queries = g.add(queries, mlp_down)

    normed = g.layer_norm(
        queries,
        weights["memory_attention.layer_norm.weight"],
        weights["memory_attention.layer_norm.bias"],
        eps=1e-5,
    )
    out = g.to_fp32(
        g.shuffle(normed, first_transpose=(0, 2, 1), reshape=(1, hidden, feat_h, feat_w))
    )
    out.name = "conditioned_feats"
    network.mark_output(out)


def _decoder_attn(
    g: GraphCtx,
    query: trt.ITensor,
    key: trt.ITensor,
    value: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    num_heads: int,
    internal_dim: int,
) -> trt.ITensor:
    head_dim = internal_dim // num_heads
    q = g.linear(
        query, weights[f"{prefix}.q_proj.weight"], weights[f"{prefix}.q_proj.bias"], fp32=True
    )
    k = g.linear(
        key, weights[f"{prefix}.k_proj.weight"], weights[f"{prefix}.k_proj.bias"], fp32=True
    )
    v = g.linear(
        value, weights[f"{prefix}.v_proj.weight"], weights[f"{prefix}.v_proj.bias"], fp32=True
    )
    q = g.shuffle(q, reshape=(1, -1, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
    k = g.shuffle(k, reshape=(1, -1, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
    v = g.shuffle(v, reshape=(1, -1, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
    attn = g.attention_mha_fp32(q, k, v, head_dim)
    attn = g.shuffle(attn, first_transpose=(0, 2, 1, 3), reshape=(1, -1, internal_dim))
    return g.linear(
        attn, weights[f"{prefix}.o_proj.weight"], weights[f"{prefix}.o_proj.bias"], fp32=True
    )


def populate_mask_decoder(
    network: trt.INetworkDefinition,
    weights: dict[str, np.ndarray],
    cfg: EdgeTamVideoFamilyConfig,
    *,
    precision: str,
    profile: trt.IOptimizationProfile | None = None,
) -> None:
    g = GraphCtx(network, precision)
    feat_h, feat_w = cfg.backbone_feature_sizes[-1]
    low_h = feat_h * 4
    low_w = feat_w * 4
    dh = cfg.decoder_hidden_size
    num_heads = cfg.decoder_num_attention_heads
    d_inner = dh // cfg.decoder_attention_downsample_rate

    img_emb = network.add_input("image_embeddings", trt.float32, (1, dh, feat_h, feat_w))
    feat_s0 = network.add_input("feat_s0", trt.float32, (1, dh // 8, low_h, low_w))
    feat_s1 = network.add_input("feat_s1", trt.float32, (1, dh // 4, feat_h * 2, feat_w * 2))
    point_coords = network.add_input("point_coords", trt.float32, (1, 1, -1, 2))
    point_labels = network.add_input("point_labels", trt.int32, (1, 1, -1))
    mask_input = network.add_input("mask_input", trt.float32, (1, 1, low_h, low_w))
    has_mask_input = network.add_input("has_mask_input", trt.float32, (1, 1, 1, 1))

    if profile is not None:
        profile.set_shape(
            "image_embeddings",
            (1, dh, feat_h, feat_w),
            (1, dh, feat_h, feat_w),
            (1, dh, feat_h, feat_w),
        )
        profile.set_shape(
            "feat_s0",
            (1, dh // 8, low_h, low_w),
            (1, dh // 8, low_h, low_w),
            (1, dh // 8, low_h, low_w),
        )
        profile.set_shape(
            "feat_s1",
            (1, dh // 4, feat_h * 2, feat_w * 2),
            (1, dh // 4, feat_h * 2, feat_w * 2),
            (1, dh // 4, feat_h * 2, feat_w * 2),
        )
        profile.set_shape(
            "point_coords", (1, 1, 1, 2), (1, 1, 4, 2), (1, 1, MAX_POINTS_PER_PROMPT, 2)
        )
        profile.set_shape("point_labels", (1, 1, 1), (1, 1, 4), (1, 1, MAX_POINTS_PER_PROMPT))
        profile.set_shape(
            "mask_input", (1, 1, low_h, low_w), (1, 1, low_h, low_w), (1, 1, low_h, low_w)
        )
        profile.set_shape("has_mask_input", (1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1))

    # Prompt encoder: pad one (0, 0) point with label -1 (pad=True in EdgeTamVideoPromptEncoder._embed_points).
    pts_2d = g.shuffle(point_coords, reshape=(1, -1, 2))
    lbl_1d = g.shuffle(point_labels, reshape=(1, -1))
    pad_pt = g.const_f32(np.zeros((1, 1, 2), dtype=np.float32))
    pad_lbl = g.const_i32(np.array([[-1]], dtype=np.int32))
    pts_cat = network.add_concatenation([pts_2d, pad_pt])
    pts_cat.axis = 1
    pts = pts_cat.get_output(0)
    lbl_cat = network.add_concatenation([lbl_1d, pad_lbl])
    lbl_cat.axis = 1
    lbl = lbl_cat.get_output(0)

    pts_shifted = g.add(pts, g.const_f32(np.array([[[0.5, 0.5]]], dtype=np.float32)))
    pts_norm = g.div(
        pts_shifted,
        g.const_f32(
            np.array(
                [[[float(cfg.prompt_image_size), float(cfg.prompt_image_size)]]], dtype=np.float32
            )
        ),
    )
    coords_unit = g.sub(
        g.mul(pts_norm, g.const_f32(np.array([[[2.0, 2.0]]], dtype=np.float32))),
        g.const_f32(np.array([[[1.0, 1.0]]], dtype=np.float32)),
    )
    pe_mat = g.const_f32(
        weights["prompt_encoder.shared_embedding.positional_embedding"], (1, 2, dh // 2)
    )
    proj = network.add_matrix_multiply(
        coords_unit, trt.MatrixOperation.NONE, pe_mat, trt.MatrixOperation.NONE
    ).get_output(0)
    proj = g.mul(proj, g.const_f32(np.array([[[2.0 * math.pi]]], dtype=np.float32)))
    sin_p = network.add_unary(proj, trt.UnaryOperation.SIN).get_output(0)
    cos_p = network.add_unary(proj, trt.UnaryOperation.COS).get_output(0)
    pe_cat = network.add_concatenation([sin_p, cos_p])
    pe_cat.axis = 2
    pt_emb = pe_cat.get_output(0)

    # Apply label rules (-1 -> not_a_point_embed, -10 -> 0, >= 0 -> + point_embed[label]).
    # Derive [1, N, dh] broadcast zeros from the finite gathered point table rather than pt_emb so
    # overflowing coordinates on ignored/padding points never propagate 0 * Inf = NaN.
    zero_i32 = g.const_i32(np.array([[0]], dtype=np.int32))
    clamped_lbl = network.add_elementwise(lbl, zero_i32, trt.ElementWiseOperation.MAX).get_output(0)
    max_lbl = g.const_i32(np.array([[cfg.prompt_num_point_embeddings - 1]], dtype=np.int32))
    clamped_lbl = network.add_elementwise(
        clamped_lbl, max_lbl, trt.ElementWiseOperation.MIN
    ).get_output(0)
    pt_table = g.const_f32(weights["prompt_encoder.point_embed.weight"])
    gathered_pt = network.add_gather(pt_table, clamped_lbl, 0).get_output(0)
    zero_pt = g.mul(gathered_pt, g.const_f32(np.array([[[0.0]]], dtype=np.float32)))

    lbl_exp = g.shuffle(lbl, reshape=(1, -1, 1))
    is_lbl_b_zero = network.add_constant(
        (1, 1, dh), trt.Weights(np.zeros((1, 1, dh), dtype=bool))
    ).get_output(0)
    zero_lbl_mask = network.add_elementwise(
        network.add_elementwise(
            zero_pt,
            g.const_f32(np.array([[[1.0]]], dtype=np.float32)),
            trt.ElementWiseOperation.GREATER,
        ).get_output(0),
        is_lbl_b_zero,
        trt.ElementWiseOperation.OR,
    ).get_output(0)

    not_pt = g.const_f32(weights["prompt_encoder.not_a_point_embed.weight"], (1, 1, dh))
    not_pt_b = g.add(zero_pt, not_pt)
    is_neg1 = network.add_elementwise(
        network.add_elementwise(
            lbl_exp, g.const_i32(np.array([[[-1]]], dtype=np.int32)), trt.ElementWiseOperation.EQUAL
        ).get_output(0),
        zero_lbl_mask,
        trt.ElementWiseOperation.OR,
    ).get_output(0)
    pt_emb = network.add_select(is_neg1, not_pt_b, pt_emb).get_output(0)

    is_pad10 = network.add_elementwise(
        network.add_elementwise(
            lbl_exp,
            g.const_i32(np.array([[[cfg.point_pad_value]]], dtype=np.int32)),
            trt.ElementWiseOperation.EQUAL,
        ).get_output(0),
        zero_lbl_mask,
        trt.ElementWiseOperation.OR,
    ).get_output(0)
    pt_emb = network.add_select(is_pad10, zero_pt, pt_emb).get_output(0)

    is_lt0 = network.add_elementwise(
        network.add_elementwise(
            lbl_exp,
            g.const_i32(np.array([[[0]]], dtype=np.int32)),
            trt.ElementWiseOperation.LESS,
        ).get_output(0),
        zero_lbl_mask,
        trt.ElementWiseOperation.OR,
    ).get_output(0)
    pt_plus_lbl = g.add(pt_emb, gathered_pt)
    sparse_emb = network.add_select(is_lt0, pt_emb, pt_plus_lbl).get_output(0)

    # Dense prompt embeddings: mask_embed(mask_input) vs no_mask_embed
    m_act = g.gelu if cfg.prompt_hidden_act == "gelu" else g.relu
    mc1 = g.conv2d(
        mask_input,
        weights["prompt_encoder.mask_embed.conv1.weight"],
        weights["prompt_encoder.mask_embed.conv1.bias"],
        stride=2,
        fp32=True,
    )
    mc1 = m_act(
        g.layer_norm(
            mc1,
            weights["prompt_encoder.mask_embed.layer_norm1.weight"],
            weights["prompt_encoder.mask_embed.layer_norm1.bias"],
            axis=1,
            eps=cfg.prompt_layer_norm_eps,
        )
    )
    mc2 = g.conv2d(
        mc1,
        weights["prompt_encoder.mask_embed.conv2.weight"],
        weights["prompt_encoder.mask_embed.conv2.bias"],
        stride=2,
        fp32=True,
    )
    mc2 = m_act(
        g.layer_norm(
            mc2,
            weights["prompt_encoder.mask_embed.layer_norm2.weight"],
            weights["prompt_encoder.mask_embed.layer_norm2.bias"],
            axis=1,
            eps=cfg.prompt_layer_norm_eps,
        )
    )
    dense_mask = g.conv2d(
        mc2,
        weights["prompt_encoder.mask_embed.conv3.weight"],
        weights["prompt_encoder.mask_embed.conv3.bias"],
        stride=1,
        fp32=True,
    )
    no_mask = g.const_f32(weights["prompt_encoder.no_mask_embed.weight"], (1, dh, 1, 1))
    zero_dense = g.mul(dense_mask, g.const_f32(np.zeros((1, 1, 1, 1), dtype=np.float32)))
    no_mask_b = g.add(g.const_f32(np.zeros((1, dh, feat_h, feat_w), dtype=np.float32)), no_mask)
    has_mask_bool = network.add_elementwise(
        has_mask_input,
        g.const_f32(np.full((1, 1, 1, 1), 0.5, dtype=np.float32)),
        trt.ElementWiseOperation.GREATER,
    ).get_output(0)
    has_mask_bool_b = network.add_elementwise(
        has_mask_bool,
        network.add_constant(
            (1, dh, feat_h, feat_w), trt.Weights(np.zeros((1, dh, feat_h, feat_w), dtype=bool))
        ).get_output(0),
        trt.ElementWiseOperation.OR,
    ).get_output(0)
    _ = zero_dense
    dense_emb = network.add_select(has_mask_bool_b, dense_mask, no_mask_b).get_output(0)

    # Mask decoder tokens: [obj_score_token (1), iou_token (1), mask_tokens (num_mask_tokens)]
    out_toks_np = np.concatenate(
        [
            weights["mask_decoder.obj_score_token.weight"],
            weights["mask_decoder.iou_token.weight"],
            weights["mask_decoder.mask_tokens.weight"],
        ],
        axis=0,
    )[None, ...]
    out_toks = g.const_f32(out_toks_np)
    tok_cat = network.add_concatenation([out_toks, sparse_emb])
    tok_cat.axis = 1
    point_embeddings = tok_cat.get_output(0)

    img_plus_dense = g.add(img_emb, dense_emb)
    seq_img = feat_h * feat_w
    keys = g.shuffle(img_plus_dense, reshape=(1, dh, seq_img), second_transpose=(0, 2, 1))

    img_pe_np = image_wide_positional_embeddings(
        weights["shared_image_embedding.positional_embedding"], feat_h
    )
    img_pe = g.const_f32(img_pe_np.reshape(1, dh, seq_img).transpose(0, 2, 1), (1, seq_img, dh))

    queries = point_embeddings
    for layer_idx in range(cfg.decoder_num_hidden_layers):
        lp = f"mask_decoder.transformer.layers.{layer_idx}"
        if layer_idx == 0:
            queries = _decoder_attn(
                g, queries, queries, queries, weights, f"{lp}.self_attn", num_heads, dh
            )
        else:
            q_pe = g.add(queries, point_embeddings)
            sa = _decoder_attn(g, q_pe, q_pe, queries, weights, f"{lp}.self_attn", num_heads, dh)
            queries = g.add(queries, sa)
        queries = g.layer_norm(
            queries,
            weights[f"{lp}.layer_norm1.weight"],
            weights[f"{lp}.layer_norm1.bias"],
            eps=1e-5,
        )

        q_pe = g.add(queries, point_embeddings)
        k_pe = g.add(keys, img_pe)
        ca1 = _decoder_attn(
            g, q_pe, k_pe, keys, weights, f"{lp}.cross_attn_token_to_image", num_heads, d_inner
        )
        queries = g.layer_norm(
            g.add(queries, ca1),
            weights[f"{lp}.layer_norm2.weight"],
            weights[f"{lp}.layer_norm2.bias"],
            eps=1e-5,
        )

        mlp_out = g.ffn(
            queries, weights, f"{lp}.mlp", cfg.decoder_num_hidden_layers, act="relu", fp32=True
        )
        queries = g.layer_norm(
            g.add(queries, mlp_out),
            weights[f"{lp}.layer_norm3.weight"],
            weights[f"{lp}.layer_norm3.bias"],
            eps=1e-5,
        )

        q_pe = g.add(queries, point_embeddings)
        k_pe = g.add(keys, img_pe)
        ca2 = _decoder_attn(
            g, k_pe, q_pe, queries, weights, f"{lp}.cross_attn_image_to_token", num_heads, d_inner
        )
        keys = g.layer_norm(
            g.add(keys, ca2),
            weights[f"{lp}.layer_norm4.weight"],
            weights[f"{lp}.layer_norm4.bias"],
            eps=1e-5,
        )

    q_pe = g.add(queries, point_embeddings)
    k_pe = g.add(keys, img_pe)
    final_ca = _decoder_attn(
        g,
        q_pe,
        k_pe,
        keys,
        weights,
        "mask_decoder.transformer.final_attn_token_to_image",
        num_heads,
        d_inner,
    )
    queries = g.layer_norm(
        g.add(queries, final_ca),
        weights["mask_decoder.transformer.layer_norm_final_attn.weight"],
        weights["mask_decoder.transformer.layer_norm_final_attn.bias"],
        eps=1e-5,
    )

    obj_tok = network.add_gather(queries, g.const_i32(np.array([0], dtype=np.int32)), 1).get_output(
        0
    )
    iou_tok = network.add_gather(queries, g.const_i32(np.array([1], dtype=np.int32)), 1).get_output(
        0
    )

    img_out = g.shuffle(keys, first_transpose=(0, 2, 1), reshape=(1, dh, feat_h, feat_w))
    up1 = g.add(
        g.deconv2d(
            img_out,
            weights["mask_decoder.upscale_conv1.weight"],
            weights["mask_decoder.upscale_conv1.bias"],
            stride=2,
            fp32=True,
        ),
        feat_s1,
    )
    up1 = g.gelu(
        g.layer_norm(
            up1,
            weights["mask_decoder.upscale_layer_norm.weight"],
            weights["mask_decoder.upscale_layer_norm.bias"],
            axis=1,
            eps=1e-6,
        )
    )
    up2 = g.gelu(
        g.add(
            g.deconv2d(
                up1,
                weights["mask_decoder.upscale_conv2.weight"],
                weights["mask_decoder.upscale_conv2.bias"],
                stride=2,
                fp32=True,
            ),
            feat_s0,
        )
    )

    hyper_list: list[trt.ITensor] = []
    mask_tok_list: list[trt.ITensor] = []
    for idx in range(cfg.num_mask_tokens):
        mt = network.add_gather(
            queries, g.const_i32(np.array([2 + idx], dtype=np.int32)), 1
        ).get_output(0)
        mask_tok_list.append(mt)
        hyper_list.append(
            g.ffn(
                mt,
                weights,
                f"mask_decoder.output_hypernetworks_mlps.{idx}",
                3,
                act="relu",
                fp32=True,
            )
        )
    hyper_cat = network.add_concatenation(hyper_list)
    hyper_cat.axis = 1
    hyper_in = hyper_cat.get_output(0)  # [1, num_mask_tokens, dh // 8]

    up_flat = g.shuffle(up2, reshape=(1, dh // 8, low_h * low_w))
    masks_flat = network.add_matrix_multiply(
        g.to_fp32(hyper_in),
        trt.MatrixOperation.NONE,
        g.to_fp32(up_flat),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    all_masks = g.to_fp32(g.shuffle(masks_flat, reshape=(1, cfg.num_mask_tokens, low_h, low_w)))

    iou_pred = g.ffn(
        iou_tok,
        weights,
        "mask_decoder.iou_prediction_head",
        cfg.decoder_iou_head_depth,
        act="relu",
        sigmoid_output=True,
        fp32=True,
    )
    all_iou = g.to_fp32(g.shuffle(iou_pred, reshape=(1, cfg.num_mask_tokens)))

    obj_score = g.ffn(
        obj_tok, weights, "mask_decoder.pred_obj_score_head", 3, act="relu", fp32=True
    )
    object_score_logits = g.to_fp32(g.shuffle(obj_score, reshape=(1, 1)))

    mt_cat = network.add_concatenation(mask_tok_list)
    mt_cat.axis = 1
    all_ptr = g.to_fp32(
        g.ffn(mt_cat.get_output(0), weights, "object_pointer_proj", 3, act="relu", fp32=True)
    )

    all_masks.name = "all_masks"
    all_iou.name = "all_iou_scores"
    all_ptr.name = "all_obj_pointers"
    object_score_logits.name = "object_score_logits"
    network.mark_output(all_masks)
    network.mark_output(all_iou)
    network.mark_output(all_ptr)
    network.mark_output(object_score_logits)


def _perceiver_attn(
    g: GraphCtx,
    query: trt.ITensor,
    key: trt.ITensor,
    value: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    *,
    pos_enc: trt.ITensor | None = None,
) -> trt.ITensor:
    inner = num_heads * head_dim
    q = g.linear(query, weights[f"{prefix}.q_proj.weight"])
    k = g.linear(key, weights[f"{prefix}.k_proj.weight"])
    v = g.linear(value, weights[f"{prefix}.v_proj.weight"])
    q = g.shuffle(q, reshape=(batch, seq_q, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
    k = g.shuffle(k, reshape=(batch, seq_kv, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
    v = g.shuffle(v, reshape=(batch, seq_kv, num_heads, head_dim), second_transpose=(0, 2, 1, 3))
    if pos_enc is not None:
        pe = g.shuffle(
            pos_enc, reshape=(batch, seq_kv, num_heads, head_dim), second_transpose=(0, 2, 1, 3)
        )
        k = g.add(k, pe)
        v = g.add(v, pe)
    out = g.attention_mha_fp32(q, k, v, head_dim)
    out = g.shuffle(out, first_transpose=(0, 2, 1, 3), reshape=(batch, seq_q, inner))
    return g.linear(out, weights[f"{prefix}.o_proj.weight"])


def _perceiver_mlp(
    g: GraphCtx, x: trt.ITensor, weights: dict[str, np.ndarray], prefix: str
) -> trt.ITensor:
    ln = g.layer_norm(
        x, weights[f"{prefix}.layer_norm.weight"], weights[f"{prefix}.layer_norm.bias"], eps=1e-5
    )
    up = g.linear(ln, weights[f"{prefix}.up_proj.weight"])
    return g.linear(g.gelu(up), weights[f"{prefix}.down_proj.weight"])


def _perceiver_layers(
    g: GraphCtx,
    latents: trt.ITensor,
    features: trt.ITensor,
    weights: dict[str, np.ndarray],
    cfg: EdgeTamVideoFamilyConfig,
    batch: int,
    seq_q: int,
    seq_kv: int,
    *,
    pos_enc: trt.ITensor | None = None,
) -> trt.ITensor:
    for layer_idx in range(cfg.perceiver_num_layers):
        lp = f"spatial_perceiver.layers.{layer_idx}"
        norm_lat = g.layer_norm(
            latents,
            weights[f"{lp}.layer_norm_latents.weight"],
            weights[f"{lp}.layer_norm_latents.bias"],
            eps=1e-5,
        )
        norm_inp = g.layer_norm(
            features,
            weights[f"{lp}.layer_norm_input.weight"],
            weights[f"{lp}.layer_norm_input.bias"],
            eps=1e-5,
        )
        ca = _perceiver_attn(
            g,
            norm_lat,
            norm_inp,
            norm_inp,
            weights,
            f"{lp}.cross_attention",
            batch,
            seq_q,
            seq_kv,
            cfg.perceiver_num_attention_heads,
            cfg.perceiver_attention_head_dim,
            pos_enc=pos_enc,
        )
        latents = g.add(latents, ca)
        latents = g.add(latents, _perceiver_mlp(g, latents, weights, f"{lp}.mlp"))

        norm_self = g.layer_norm(
            latents,
            weights[f"{lp}.layer_norm_self.weight"],
            weights[f"{lp}.layer_norm_self.bias"],
            eps=1e-5,
        )
        sa = _perceiver_attn(
            g,
            norm_self,
            norm_self,
            norm_self,
            weights,
            f"{lp}.self_attention",
            batch,
            seq_q,
            seq_q,
            cfg.perceiver_num_attention_heads,
            cfg.perceiver_attention_head_dim,
        )
        latents = g.add(latents, sa)
        latents = g.add(latents, _perceiver_mlp(g, latents, weights, f"{lp}.self_mlp"))
    return g.layer_norm(
        latents,
        weights["spatial_perceiver.layer_norm.weight"],
        weights["spatial_perceiver.layer_norm.bias"],
        eps=1e-5,
    )


def populate_memory_encoder(
    network: trt.INetworkDefinition,
    weights: dict[str, np.ndarray],
    cfg: EdgeTamVideoFamilyConfig,
    *,
    precision: str,
) -> None:
    g = GraphCtx(network, precision)
    feat_h, feat_w = cfg.backbone_feature_sizes[-1]
    meh = cfg.memory_encoder_hidden_size
    mem_ch = cfg.memory_encoder_output_channels

    vision_feats = network.add_input("vision_feats", trt.float32, (1, meh, feat_h, feat_w))
    high_res = network.add_input(
        "pred_masks_high_res", trt.float32, (1, 1, cfg.image_size, cfg.image_size)
    )
    is_mask_from_pts = network.add_input("is_mask_from_pts", trt.float32, (1, 1, 1, 1))
    is_obj_appearing = network.add_input("is_obj_appearing", trt.float32, (1, 1, 1, 1))

    zero_4d = g.const_f32(np.zeros((1, 1, 1, 1), dtype=np.float32))
    one_4d = g.const_f32(np.ones((1, 1, 1, 1), dtype=np.float32))
    gt_zero = network.add_elementwise(
        high_res, zero_4d, trt.ElementWiseOperation.GREATER
    ).get_output(0)
    ones_hr = g.add(g.mul(high_res, zero_4d), one_4d)
    zeros_hr = g.mul(high_res, zero_4d)
    bin_mask = network.add_select(gt_zero, ones_hr, zeros_hr).get_output(0)
    sig_mask = g.sigmoid(high_res)
    mask_prob = g.add(
        g.mul(bin_mask, is_mask_from_pts),
        g.mul(sig_mask, g.sub(one_4d, is_mask_from_pts)),
    )
    mask_for_mem = g.add(
        g.mul(
            mask_prob,
            g.const_f32(np.array(cfg.sigmoid_scale_for_mem_enc, dtype=np.float32), (1, 1, 1, 1)),
        ),
        g.const_f32(np.array(cfg.sigmoid_bias_for_mem_enc, dtype=np.float32), (1, 1, 1, 1)),
    )

    num_md_layers = int(
        math.log2(cfg.mask_downsampler_total_stride) // math.log2(cfg.mask_downsampler_stride)
    )
    md_act = g.gelu if cfg.mask_downsampler_hidden_act == "gelu" else g.relu
    m = mask_for_mem
    for layer_idx in range(num_md_layers):
        lp = f"memory_encoder.mask_downsampler.layers.{layer_idx}"
        m = g.conv2d(
            m,
            weights[f"{lp}.conv.weight"],
            weights[f"{lp}.conv.bias"],
            stride=cfg.mask_downsampler_stride,
            padding=cfg.mask_downsampler_padding,
        )
        m = md_act(
            g.layer_norm(
                m,
                weights[f"{lp}.layer_norm.weight"],
                weights[f"{lp}.layer_norm.bias"],
                axis=1,
                eps=1e-6,
            )
        )
    m = g.conv2d(
        m,
        weights["memory_encoder.mask_downsampler.final_conv.weight"],
        weights["memory_encoder.mask_downsampler.final_conv.bias"],
    )

    vf = g.conv2d(
        vision_feats,
        weights["memory_encoder.feature_projection.weight"],
        weights["memory_encoder.feature_projection.bias"],
    )
    fused = g.add(vf, m)
    mf_act = g.gelu if cfg.memory_fuser_hidden_act == "gelu" else g.relu
    fdim = cfg.memory_fuser_embed_dim
    for layer_idx in range(cfg.memory_fuser_num_layers):
        lp = f"memory_encoder.memory_fuser.layers.{layer_idx}"
        residual = fused
        h = g.conv2d(
            fused,
            weights[f"{lp}.depthwise_conv.weight"],
            weights[f"{lp}.depthwise_conv.bias"],
            stride=1,
            padding=cfg.memory_fuser_padding,
            groups=fdim,
        )
        h = g.layer_norm(
            h,
            weights[f"{lp}.layer_norm.weight"],
            weights[f"{lp}.layer_norm.bias"],
            axis=1,
            eps=1e-6,
        )
        h_nhwc = g.shuffle(h, first_transpose=(0, 2, 3, 1))
        h_nhwc = g.linear(
            h_nhwc, weights[f"{lp}.pointwise_conv1.weight"], weights[f"{lp}.pointwise_conv1.bias"]
        )
        h_nhwc = mf_act(h_nhwc)
        h_nhwc = g.linear(
            h_nhwc, weights[f"{lp}.pointwise_conv2.weight"], weights[f"{lp}.pointwise_conv2.bias"]
        )
        h_nhwc = g.mul(h_nhwc, g.const_f32(weights[f"{lp}.scale"], (1, 1, 1, fdim)))
        h_nchw = g.shuffle(h_nhwc, first_transpose=(0, 3, 1, 2))
        fused = g.add(residual, h_nchw)

    mem_spatial = g.conv2d(
        fused,
        weights["memory_encoder.projection.weight"],
        weights["memory_encoder.projection.bias"],
    )
    if cfg.enable_occlusion_spatial_embedding:
        occ = g.const_f32(weights["occlusion_spatial_embedding_parameter"], (1, mem_ch, 1, 1))
        mem_spatial = g.add(mem_spatial, g.mul(g.sub(one_4d, is_obj_appearing), occ))
    else:
        # Preserve graph dependency on is_obj_appearing so TensorRT keeps the declared input active.
        mem_spatial = g.add(mem_spatial, g.mul(is_obj_appearing, zero_4d))

    out_parts: list[trt.ITensor] = []
    if cfg.perceiver_num_latents > 0:
        lat_1d = g.const_f32(
            weights["spatial_perceiver.latents_1d"],
            (1, cfg.perceiver_num_latents, cfg.perceiver_hidden_size),
        )
        flat_feat = g.shuffle(
            mem_spatial, first_transpose=(0, 2, 3, 1), reshape=(1, feat_h * feat_w, mem_ch)
        )
        pos_enc_np = (
            sine_position_embedding_2d(mem_ch // 2, feat_h, feat_w, normalize=True)
            .transpose(0, 2, 3, 1)
            .reshape(1, feat_h * feat_w, mem_ch)
        )
        pos_enc_1d = g.const_f32(pos_enc_np)
        out_1d = _perceiver_layers(
            g,
            lat_1d,
            flat_feat,
            weights,
            cfg,
            1,
            cfg.perceiver_num_latents,
            feat_h * feat_w,
            pos_enc=pos_enc_1d,
        )
        out_parts.append(out_1d)

    if cfg.perceiver_num_latents_2d > 0:
        num_win = math.isqrt(cfg.perceiver_num_latents_2d)
        win_sz = feat_h // num_win
        lat_2d = g.const_f32(
            weights["spatial_perceiver.latents_2d"],
            (cfg.perceiver_num_latents_2d, 1, cfg.perceiver_hidden_size),
        )
        nhwc = g.shuffle(mem_spatial, first_transpose=(0, 2, 3, 1))
        win_6d = g.shuffle(
            nhwc,
            reshape=(1, num_win, win_sz, num_win, win_sz, mem_ch),
            second_transpose=(0, 1, 3, 2, 4, 5),
        )
        win_flat = g.shuffle(
            win_6d, reshape=(cfg.perceiver_num_latents_2d, win_sz * win_sz, mem_ch)
        )
        out_2d = _perceiver_layers(
            g,
            lat_2d,
            win_flat,
            weights,
            cfg,
            cfg.perceiver_num_latents_2d,
            1,
            win_sz * win_sz,
        )
        out_2d = g.shuffle(
            out_2d, reshape=(1, cfg.perceiver_num_latents_2d, cfg.perceiver_hidden_size)
        )
        out_parts.append(out_2d)

    if len(out_parts) == 1:
        combined = g.to_fp32(out_parts[0])
    else:
        cat = network.add_concatenation([g.to_fp32(p) for p in out_parts])
        cat.axis = 1
        combined = cat.get_output(0)

    combined.name = "maskmem_features"
    network.mark_output(combined)
