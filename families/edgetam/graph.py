# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit STRONGLY_TYPED TensorRT Python API graphs for EdgeTAM.

Both the RepViT+FPN vision encoder and the SAM2-style prompt encoder / mask
decoder are authored directly with the TensorRT Python API using the checkpoint's
ONNX files as validated weight and topology containers.

Precision policy:
- `fp32` builds every layer in float32 with TF32 disabled for close parity with
  the FP32 ONNX reference.
- `fp16` runs convolutions, deconvolutions, and linear projections in float16
  while keeping numerically sensitive operations in float32:
  * Vision encoder: Squeeze-Excitation global spatial `ReduceMean` (256x256 sum
    would overflow float16), `Sigmoid`, GELU (`Div`/`Erf`/`Add`/`Mul`), FPN
    `Resize`, and exported neck embeddings.
  * Mask decoder: prompt Fourier positional encoding (`sin`/`cos`), all
    `LayerNormalization` layers (mean/variance/rsqrt/affine), attention score
    products (pre-scaled by `head_dim**-0.25`), `Softmax`, attention value
    accumulation, `upscale_layer_norm`, GELU, the final hypernetwork mask dot
    product, `iou_scores` `Sigmoid`, and `object_score_logits`.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import tensorrt as trt

from .config import EdgeTamConfig, TRANSFORMER_LAYER_NORM_EPS, UPSCALE_LAYER_NORM_EPS
from .weights import OnnxArchive


_FP16_MAX = float(np.finfo(np.float16).max)
_TWO_PI_F32 = float(np.float32(2.0 * math.pi))


class _GraphContext:
    """Strongly-typed TensorRT graph helper holding owned weight buffers."""

    def __init__(self, network: trt.INetworkDefinition, precision: str) -> None:
        self.network = network
        self.precision = precision
        self.compute_dtype = trt.float16 if precision == "fp16" else trt.float32
        self._buffers: list[np.ndarray] = []

    def _keep(self, array: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
        self._buffers.append(arr)
        return arr

    def _convert_weight(self, array: np.ndarray, dtype: trt.DataType, name: str) -> np.ndarray:
        f32 = np.asarray(array, dtype=np.float32)
        if not np.all(np.isfinite(f32)):
            raise ValueError(f"EdgeTAM weight {name!r} contains non-finite values")
        if dtype == trt.float16:
            max_abs = float(np.max(np.abs(f32))) if f32.size else 0.0
            if max_abs > _FP16_MAX:
                raise ValueError(
                    f"EdgeTAM weight {name!r} exceeds float16 range (max_abs={max_abs})"
                )
            return self._keep(f32.astype(np.float16))
        if dtype == trt.float32:
            return self._keep(f32)
        raise ValueError(f"unsupported weight dtype: {dtype}")

    def const(
        self, array: np.ndarray, dtype: trt.DataType | None = None, name: str = ""
    ) -> trt.ITensor:
        if dtype is None:
            if array.dtype == np.float32:
                arr = self._keep(array)
            elif array.dtype == np.float16:
                arr = self._keep(array)
            elif array.dtype == np.int32:
                arr = self._keep(array)
            elif array.dtype == np.int64:
                arr = self._keep(array)
            else:
                raise ValueError(f"unsupported constant dtype {array.dtype} for {name!r}")
        elif dtype in (trt.float32, trt.float16):
            arr = self._convert_weight(array, dtype, name or "const")
        elif dtype == trt.int32:
            arr = self._keep(np.asarray(array, dtype=np.int32))
        elif dtype == trt.int64:
            arr = self._keep(np.asarray(array, dtype=np.int64))
        else:
            raise ValueError(f"unsupported constant target dtype: {dtype}")
        layer = self.network.add_constant(tuple(arr.shape), trt.Weights(arr))
        if name:
            layer.name = name
        return layer.get_output(0)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType, name: str = "") -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        layer = self.network.add_cast(tensor, dtype)
        if name:
            layer.name = name
        return layer.get_output(0)

    def reshape(self, tensor: trt.ITensor, shape: tuple[int, ...], name: str = "") -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        if name:
            layer.name = name
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, perm: tuple[int, ...], name: str = "") -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = perm
        if name:
            layer.name = name
        return layer.get_output(0)

    def _align_ranks(
        self, a: trt.ITensor, b: trt.ITensor, name: str
    ) -> tuple[trt.ITensor, trt.ITensor]:
        ra, rb = len(a.shape), len(b.shape)
        if ra == rb:
            return a, b
        if ra < rb:
            a = self.reshape(a, (1,) * (rb - ra) + tuple(a.shape), f"{name}_rank_a")
        else:
            b = self.reshape(b, (1,) * (ra - rb) + tuple(b.shape), f"{name}_rank_b")
        return a, b

    def elem(
        self,
        op: trt.ElementWiseOperation,
        a: trt.ITensor,
        b: trt.ITensor,
        name: str = "",
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        if dtype is not None:
            a = self.cast(a, dtype, f"{name}_ca" if name else "")
            b = self.cast(b, dtype, f"{name}_cb" if name else "")
        elif a.dtype != b.dtype:
            target = trt.float32 if (a.dtype == trt.float32 or b.dtype == trt.float32) else a.dtype
            a = self.cast(a, target, f"{name}_ca" if name else "")
            b = self.cast(b, target, f"{name}_cb" if name else "")
        a, b = self._align_ranks(a, b, name or "elem")
        layer = self.network.add_elementwise(a, b, op)
        if name:
            layer.name = name
        return layer.get_output(0)

    def unary(self, op: trt.UnaryOperation, x: trt.ITensor, name: str = "") -> trt.ITensor:
        layer = self.network.add_unary(x, op)
        if name:
            layer.name = name
        return layer.get_output(0)

    def activation(self, kind: trt.ActivationType, x: trt.ITensor, name: str = "") -> trt.ITensor:
        layer = self.network.add_activation(x, kind)
        if name:
            layer.name = name
        return layer.get_output(0)

    def gelu_fp32(self, x: trt.ITensor, name: str) -> trt.ITensor:
        x32 = self.cast(x, trt.float32, f"{name}_in32")
        rank = len(x32.shape)
        unit = (1,) * rank
        inv_sqrt2 = self.const(np.full(unit, 1.0 / math.sqrt(2.0), dtype=np.float32), trt.float32)
        one = self.const(np.full(unit, 1.0, dtype=np.float32), trt.float32)
        half = self.const(np.full(unit, 0.5, dtype=np.float32), trt.float32)
        scaled = self.elem(trt.ElementWiseOperation.PROD, x32, inv_sqrt2, f"{name}_scale")
        erfed = self.unary(trt.UnaryOperation.ERF, scaled, f"{name}_erf")
        plus1 = self.elem(trt.ElementWiseOperation.SUM, erfed, one, f"{name}_add1")
        gated = self.elem(trt.ElementWiseOperation.PROD, x32, plus1, f"{name}_mulx")
        return self.elem(trt.ElementWiseOperation.PROD, gated, half, f"{name}_half")

    def layer_norm_fp32(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
        name: str,
    ) -> trt.ITensor:
        x32 = self.cast(x, trt.float32, f"{name}_in32")
        rank = len(x32.shape)
        axis_mask = 1 << (rank - 1)
        mean = self.network.add_reduce(x32, trt.ReduceOperation.AVG, axis_mask, True)
        mean.name = f"{name}_mean"
        diff = self.elem(trt.ElementWiseOperation.SUB, x32, mean.get_output(0), f"{name}_diff")
        sq = self.elem(trt.ElementWiseOperation.PROD, diff, diff, f"{name}_sq")
        var = self.network.add_reduce(sq, trt.ReduceOperation.AVG, axis_mask, True)
        var.name = f"{name}_var"
        eps_t = self.const(np.full((1,) * rank, eps, dtype=np.float32), trt.float32)
        var_eps = self.elem(
            trt.ElementWiseOperation.SUM, var.get_output(0), eps_t, f"{name}_vareps"
        )
        std = self.unary(trt.UnaryOperation.SQRT, var_eps, f"{name}_sqrt")
        normed = self.elem(trt.ElementWiseOperation.DIV, diff, std, f"{name}_div")
        affine_shape = (1,) * (rank - 1) + (weight.shape[0],)
        w_t = self.const(weight.reshape(affine_shape), trt.float32, f"{name}_w")
        b_t = self.const(bias.reshape(affine_shape), trt.float32, f"{name}_b")
        scaled = self.elem(trt.ElementWiseOperation.PROD, normed, w_t, f"{name}_scale")
        return self.elem(trt.ElementWiseOperation.SUM, scaled, b_t, f"{name}_bias")

    def linear(
        self,
        x: trt.ITensor,
        weight_in_out: np.ndarray,
        bias: np.ndarray,
        name: str,
        *,
        force_fp32: bool = False,
    ) -> trt.ITensor:
        dtype = trt.float32 if force_fp32 else self.compute_dtype
        x_in = self.cast(x, dtype, f"{name}_xin")
        # weight_in_out is [in_features, out_features] matching the ONNX MatMul layout.
        rank = len(x_in.shape)
        w_shape = (1,) * (rank - 2) + tuple(weight_in_out.shape)
        w_t = self.const(weight_in_out.reshape(w_shape), dtype, f"{name}_w")
        mm = self.network.add_matrix_multiply(
            x_in, trt.MatrixOperation.NONE, w_t, trt.MatrixOperation.NONE
        )
        mm.name = f"{name}_mm"
        b_shape = (1,) * (rank - 1) + (bias.shape[0],)
        b_t = self.const(bias.reshape(b_shape), dtype, f"{name}_b")
        return self.elem(
            trt.ElementWiseOperation.SUM, mm.get_output(0), b_t, f"{name}_add", dtype=dtype
        )

    def conv2d(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: tuple[int, int],
        pad: tuple[int, int],
        groups: int,
        name: str,
        force_fp32: bool = False,
    ) -> trt.ITensor:
        dtype = trt.float32 if force_fp32 else self.compute_dtype
        x_in = self.cast(x, dtype, f"{name}_xin")
        w_arr = self._convert_weight(weight, dtype, f"{name}_w")
        b_weights = (
            trt.Weights(self._convert_weight(bias, dtype, f"{name}_b"))
            if bias is not None
            else trt.Weights()
        )
        cout = int(weight.shape[0])
        kh, kw = int(weight.shape[2]), int(weight.shape[3])
        conv = self.network.add_convolution_nd(x_in, cout, (kh, kw), trt.Weights(w_arr), b_weights)
        conv.stride_nd = stride
        conv.padding_nd = pad
        conv.num_groups = groups
        conv.name = name
        return conv.get_output(0)

    def deconv2d(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        stride: tuple[int, int],
        name: str,
        force_fp32: bool = False,
    ) -> trt.ITensor:
        dtype = trt.float32 if force_fp32 else self.compute_dtype
        x_in = self.cast(x, dtype, f"{name}_xin")
        w_arr = self._convert_weight(weight, dtype, f"{name}_w")
        b_arr = self._convert_weight(bias, dtype, f"{name}_b")
        cout = int(weight.shape[1])
        kh, kw = int(weight.shape[2]), int(weight.shape[3])
        deconv = self.network.add_deconvolution_nd(
            x_in, cout, (kh, kw), trt.Weights(w_arr), trt.Weights(b_arr)
        )
        deconv.stride_nd = stride
        deconv.padding_nd = (0, 0)
        deconv.name = name
        return deconv.get_output(0)


def _node_attr(node: Any, name: str, default: Any = None) -> Any:
    import onnx

    for attr in node.attribute:
        if attr.name == name:
            return onnx.helper.get_attribute_value(attr)
    return default


def populate_vision_encoder_network(
    network: trt.INetworkDefinition,
    archive: OnnxArchive,
    config: EdgeTamConfig,
    precision: str,
) -> _GraphContext:
    """Author the EdgeTAM RepViT+FPN vision encoder as a STRONGLY_TYPED TRT network."""
    ctx = _GraphContext(network, precision)
    pixel_values = network.add_input(
        "pixel_values", trt.float32, (1, 3, config.image_size, config.image_size)
    )
    tensors: dict[str, trt.ITensor] = {"pixel_values": pixel_values}

    const_cache: dict[tuple[str, trt.DataType | None], trt.ITensor] = {}

    def get_tensor(name: str, dtype: trt.DataType | None = None) -> trt.ITensor:
        if name in tensors:
            t = tensors[name]
            return ctx.cast(t, dtype) if dtype is not None else t
        if name in archive.arrays:
            key = (name, dtype)
            if key not in const_cache:
                arr = archive.arrays[name]
                target = (
                    dtype
                    if dtype is not None
                    else (trt.float32 if arr.dtype == np.float32 else None)
                )
                const_cache[key] = ctx.const(arr, target)
            return const_cache[key]
        raise KeyError(f"EdgeTAM vision_encoder missing tensor {name!r}")

    for node in archive.node_list:
        op = node.op_type
        out_name = node.output[0]
        if op == "Conv":
            if len(node.input) != 3:
                raise ValueError(f"EdgeTAM Conv node {node.name!r} expected 3 inputs")
            auto_pad = _node_attr(node, "auto_pad", b"NOTSET")
            if auto_pad != b"NOTSET":
                raise ValueError(
                    f"EdgeTAM Conv node {node.name!r} unsupported auto_pad={auto_pad!r}"
                )
            dilations = tuple(int(v) for v in _node_attr(node, "dilations", [1, 1]))
            if dilations != (1, 1):
                raise ValueError(
                    f"EdgeTAM Conv node {node.name!r} unsupported dilations={dilations}"
                )
            pads = tuple(int(v) for v in _node_attr(node, "pads", [0, 0, 0, 0]))
            if len(pads) != 4 or pads[0] != pads[2] or pads[1] != pads[3]:
                raise ValueError(f"EdgeTAM Conv node {node.name!r} unsupported pads={pads}")
            strides = tuple(int(v) for v in _node_attr(node, "strides", [1, 1]))
            groups = int(_node_attr(node, "group", 1))
            weight = archive.arrays[node.input[1]]
            bias = archive.arrays[node.input[2]]
            if weight.ndim != 4 or bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
                raise ValueError(f"EdgeTAM Conv node {node.name!r} invalid weight/bias shapes")
            x = get_tensor(node.input[0])
            tensors[out_name] = ctx.conv2d(
                x,
                weight,
                bias,
                stride=strides,
                pad=(pads[0], pads[1]),
                groups=groups,
                name=node.name,
            )
        elif op == "Relu":
            x = get_tensor(node.input[0])
            tensors[out_name] = ctx.activation(trt.ActivationType.RELU, x, node.name)
        elif op == "Sigmoid":
            # Sigmoid runs in FP32 to avoid FP16 precision loss in Squeeze-Excitation gates.
            x32 = get_tensor(node.input[0], trt.float32)
            tensors[out_name] = ctx.activation(trt.ActivationType.SIGMOID, x32, node.name)
        elif op == "ReduceMean":
            # Global spatial ReduceMean over up to 256x256=65536 elements overflows FP16; accumulate in FP32.
            x32 = get_tensor(node.input[0], trt.float32)
            axes = tuple(int(v) for v in archive.arrays[node.input[1]].ravel())
            keepdims = bool(_node_attr(node, "keepdims", 1))
            rank = len(x32.shape)
            mask = 0
            for ax in axes:
                norm_ax = ax + rank if ax < 0 else ax
                if norm_ax < 0 or norm_ax >= rank:
                    raise ValueError(f"EdgeTAM ReduceMean axis {ax} out of range for rank {rank}")
                mask |= 1 << norm_ax
            layer = network.add_reduce(x32, trt.ReduceOperation.AVG, mask, keepdims)
            layer.name = node.name
            tensors[out_name] = layer.get_output(0)
        elif op == "Div":
            # GELU scaling x / sqrt(2) stays in FP32.
            a = get_tensor(node.input[0], trt.float32)
            b = get_tensor(node.input[1], trt.float32)
            tensors[out_name] = ctx.elem(
                trt.ElementWiseOperation.DIV, a, b, node.name, dtype=trt.float32
            )
        elif op == "Erf":
            x32 = get_tensor(node.input[0], trt.float32)
            tensors[out_name] = ctx.unary(trt.UnaryOperation.ERF, x32, node.name)
        elif op == "Add":
            a = get_tensor(node.input[0])
            b = get_tensor(node.input[1])
            # Promote when either side is FP32 (e.g., GELU erf+1, FPN upsample add, no_memory_embedding).
            target = (
                trt.float32
                if (a.dtype == trt.float32 or b.dtype == trt.float32)
                else ctx.compute_dtype
            )
            tensors[out_name] = ctx.elem(
                trt.ElementWiseOperation.SUM, a, b, node.name, dtype=target
            )
        elif op == "Mul":
            a = get_tensor(node.input[0])
            b = get_tensor(node.input[1])
            target = (
                trt.float32
                if (a.dtype == trt.float32 or b.dtype == trt.float32)
                else ctx.compute_dtype
            )
            tensors[out_name] = ctx.elem(
                trt.ElementWiseOperation.PROD, a, b, node.name, dtype=target
            )
        elif op == "Resize":
            mode = _node_attr(node, "mode", b"nearest")
            coord_mode = _node_attr(node, "coordinate_transformation_mode", b"asymmetric")
            nearest_mode = _node_attr(node, "nearest_mode", b"floor")
            if mode != b"nearest" or coord_mode != b"asymmetric" or nearest_mode != b"floor":
                raise ValueError(
                    f"EdgeTAM Resize node {node.name!r} unsupported modes: {mode}, {coord_mode}, {nearest_mode}"
                )
            scales = [float(v) for v in archive.arrays[node.input[2]].ravel()]
            if len(scales) != 4:
                raise ValueError(f"EdgeTAM Resize scales must have 4 elements, got {scales}")
            x32 = get_tensor(node.input[0], trt.float32)
            layer = network.add_resize(x32)
            layer.resize_mode = trt.InterpolationMode.NEAREST
            layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
            layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
            layer.scales = scales
            layer.name = node.name
            tensors[out_name] = layer.get_output(0)
        elif op == "Reshape":
            x = get_tensor(node.input[0])
            raw_shape = [int(v) for v in archive.arrays[node.input[1]].ravel()]
            # Batch size is fixed to 1; resolve -1 explicitly.
            total = int(math.prod(int(d) for d in x.shape))
            if raw_shape.count(-1) == 1:
                known = int(math.prod(d for d in raw_shape if d != -1))
                if known <= 0 or total % known != 0:
                    raise ValueError(
                        f"EdgeTAM Reshape {node.name!r} incompatible shape {raw_shape} for {x.shape}"
                    )
                resolved = tuple(total // known if d == -1 else d for d in raw_shape)
            else:
                resolved = tuple(raw_shape)
            tensors[out_name] = ctx.reshape(x, resolved, node.name)
        elif op == "Transpose":
            perm = tuple(int(v) for v in _node_attr(node, "perm"))
            x = get_tensor(node.input[0])
            tensors[out_name] = ctx.transpose(x, perm, node.name)
        else:
            raise ValueError(
                f"EdgeTAM vision_encoder unsupported ONNX op {op!r} at node {node.name!r}"
            )

    expected_outputs = (
        ("image_embeddings.0", "image_embeddings_0", (1, 32, 256, 256)),
        ("image_embeddings.1", "image_embeddings_1", (1, 64, 128, 128)),
        ("image_embeddings.2", "image_embeddings_2", (1, 256, 64, 64)),
    )
    for onnx_name, trt_name, expected_shape in expected_outputs:
        out = ctx.cast(tensors[onnx_name], trt.float32, f"out_{trt_name}")
        if tuple(int(d) for d in out.shape) != expected_shape:
            raise ValueError(
                f"EdgeTAM vision_encoder output {trt_name!r} has shape {tuple(out.shape)}, "
                f"expected {expected_shape}"
            )
        out.name = trt_name
        network.mark_output(out)
    return ctx


def _decoder_attention(
    ctx: _GraphContext,
    archive: OnnxArchive,
    q: trt.ITensor,
    k: trt.ITensor,
    v: trt.ITensor,
    *,
    prefix: str,
    hidden_size: int,
    internal_dim: int,
    num_heads: int,
    q_len_tensor: trt.ITensor | None,
    k_len_tensor: trt.ITensor | None,
    static_q_len: int | None,
    static_k_len: int | None,
) -> trt.ITensor:
    """Multi-head attention with FP32 QK^T (pre-scaled), Softmax, and PV accumulation."""
    dot = prefix.lstrip("/").replace("/", ".")
    head_dim = internal_dim // num_heads
    qw = archive.node_parameter(
        f"{prefix}/q_proj/MatMul", 1, (hidden_size, internal_dim), operation="MatMul"
    )
    qb = archive.named(f"{dot}.q_proj.bias", (internal_dim,))
    kw = archive.node_parameter(
        f"{prefix}/k_proj/MatMul", 1, (hidden_size, internal_dim), operation="MatMul"
    )
    kb = archive.named(f"{dot}.k_proj.bias", (internal_dim,))
    vw = archive.node_parameter(
        f"{prefix}/v_proj/MatMul", 1, (hidden_size, internal_dim), operation="MatMul"
    )
    vb = archive.named(f"{dot}.v_proj.bias", (internal_dim,))
    ow = archive.node_parameter(
        f"{prefix}/o_proj/MatMul", 1, (internal_dim, hidden_size), operation="MatMul"
    )
    ob = archive.named(f"{dot}.o_proj.bias", (hidden_size,))

    q_proj = ctx.linear(q, qw, qb, f"{dot}.q_proj")
    k_proj = ctx.linear(k, kw, kb, f"{dot}.k_proj")
    v_proj = ctx.linear(v, vw, vb, f"{dot}.v_proj")

    def split_heads(
        t: trt.ITensor, static_len: int | None, len_t: trt.ITensor | None, tag: str
    ) -> trt.ITensor:
        t32 = ctx.cast(t, trt.float32, f"{dot}.{tag}_f32")
        sh = ctx.network.add_shuffle(t32)
        if static_len is not None:
            sh.reshape_dims = (1, static_len, num_heads, head_dim)
        else:
            assert len_t is not None
            shape_t = ctx.network.add_concatenation(
                [
                    ctx.const(np.array([1], dtype=np.int64), trt.int64),
                    len_t,
                    ctx.const(np.array([num_heads, head_dim], dtype=np.int64), trt.int64),
                ]
            )
            shape_t.axis = 0
            sh.set_input(1, shape_t.get_output(0))
        sh.second_transpose = (0, 2, 1, 3)
        sh.name = f"{dot}.{tag}_heads"
        return sh.get_output(0)

    qh = split_heads(q_proj, static_q_len, q_len_tensor, "q")
    kh = split_heads(k_proj, static_k_len, k_len_tensor, "k")
    vh = split_heads(v_proj, static_k_len, k_len_tensor, "v")

    # Pre-scale both Q and K by head_dim**-0.25 in FP32 to prevent dot-product overflow.
    scale_val = float(head_dim**-0.25)
    scale_t = ctx.const(np.full((1, 1, 1, 1), scale_val, dtype=np.float32), trt.float32)
    qh_s = ctx.elem(trt.ElementWiseOperation.PROD, qh, scale_t, f"{dot}.q_scale", dtype=trt.float32)
    kh_s = ctx.elem(trt.ElementWiseOperation.PROD, kh, scale_t, f"{dot}.k_scale", dtype=trt.float32)

    scores = ctx.network.add_matrix_multiply(
        qh_s, trt.MatrixOperation.NONE, kh_s, trt.MatrixOperation.TRANSPOSE
    )
    scores.name = f"{dot}.qk"
    sm = ctx.network.add_softmax(scores.get_output(0))
    sm.axes = 1 << 3
    sm.name = f"{dot}.softmax"
    pv = ctx.network.add_matrix_multiply(
        sm.get_output(0), trt.MatrixOperation.NONE, vh, trt.MatrixOperation.NONE
    )
    pv.name = f"{dot}.pv"

    merge = ctx.network.add_shuffle(pv.get_output(0))
    merge.first_transpose = (0, 2, 1, 3)
    if static_q_len is not None:
        merge.reshape_dims = (1, static_q_len, internal_dim)
    else:
        assert q_len_tensor is not None
        out_shape = ctx.network.add_concatenation(
            [
                ctx.const(np.array([1], dtype=np.int64), trt.int64),
                q_len_tensor,
                ctx.const(np.array([internal_dim], dtype=np.int64), trt.int64),
            ]
        )
        out_shape.axis = 0
        merge.set_input(1, out_shape.get_output(0))
    merge.name = f"{dot}.merge"
    return ctx.linear(merge.get_output(0), ow, ob, f"{dot}.o_proj")


def _mlp3(
    ctx: _GraphContext,
    archive: OnnxArchive,
    x: trt.ITensor,
    *,
    prefix: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    force_fp32: bool = False,
) -> trt.ITensor:
    dot = prefix.lstrip("/").replace("/", ".")
    w0 = archive.node_parameter(
        f"{prefix}/proj_in/MatMul", 1, (in_dim, hidden_dim), operation="MatMul"
    )
    b0 = archive.named(f"{dot}.proj_in.bias", (hidden_dim,))
    w1 = archive.node_parameter(
        f"{prefix}/layers.0/MatMul", 1, (hidden_dim, hidden_dim), operation="MatMul"
    )
    b1 = archive.named(f"{dot}.layers.0.bias", (hidden_dim,))
    w2 = archive.node_parameter(
        f"{prefix}/proj_out/MatMul", 1, (hidden_dim, out_dim), operation="MatMul"
    )
    b2 = archive.named(f"{dot}.proj_out.bias", (out_dim,))

    h = ctx.activation(
        trt.ActivationType.RELU,
        ctx.linear(x, w0, b0, f"{dot}.proj_in", force_fp32=force_fp32),
        f"{dot}.relu0",
    )
    h = ctx.activation(
        trt.ActivationType.RELU,
        ctx.linear(h, w1, b1, f"{dot}.layers.0", force_fp32=force_fp32),
        f"{dot}.relu1",
    )
    return ctx.linear(h, w2, b2, f"{dot}.proj_out", force_fp32=force_fp32)


def populate_mask_decoder_network(
    network: trt.INetworkDefinition,
    archive: OnnxArchive,
    config: EdgeTamConfig,
    precision: str,
) -> _GraphContext:
    """Author the EdgeTAM prompt encoder + TwoWay mask decoder as a STRONGLY_TYPED TRT network."""
    ctx = _GraphContext(network, precision)
    hidden = config.hidden_size
    grid = config.embedding_grid_size
    spatial_tokens = grid * grid
    num_heads = config.num_attention_heads
    cross_dim = hidden // config.attention_downsample_rate

    emb0 = network.add_input("image_embeddings_0", trt.float32, (1, 32, 256, 256))
    emb1 = network.add_input("image_embeddings_1", trt.float32, (1, 64, 128, 128))
    emb2 = network.add_input("image_embeddings_2", trt.float32, (1, hidden, grid, grid))
    point_coords = network.add_input("point_coords", trt.float32, (1, -1, 2))
    point_labels = network.add_input("point_labels", trt.int32, (1, -1))

    # --- Prompt Encoder (all FP32) ---
    pos_matrix = archive.named(
        "prompt_encoder.shared_embedding.positional_embedding", (2, hidden // 2)
    )
    point_embed_w = archive.named(
        "prompt_encoder.point_embed.weight", (config.num_point_embeddings, hidden)
    )
    not_a_point_w = archive.named("prompt_encoder.not_a_point_embed.weight", (1, hidden))
    output_tokens_w = archive.named("/mask_decoder/Expand_output_0", (1, 1, 6, hidden))[0]
    no_mask_embed_w = archive.named("onnx::Expand_2049", (1, hidden, 1, 1))
    image_pe_w = archive.named("/Expand_22_output_0", (1, hidden, grid, grid))

    half_c = ctx.const(np.full((1, 1, 1), 0.5, dtype=np.float32), trt.float32)
    inv_img = ctx.const(
        np.full((1, 1, 1), 1.0 / float(config.image_size), dtype=np.float32), trt.float32
    )
    two_c = ctx.const(np.full((1, 1, 1), 2.0, dtype=np.float32), trt.float32)
    one_c = ctx.const(np.full((1, 1, 1), 1.0, dtype=np.float32), trt.float32)
    two_pi = ctx.const(np.full((1, 1, 1), _TWO_PI_F32, dtype=np.float32), trt.float32)

    shifted = ctx.elem(
        trt.ElementWiseOperation.SUM, point_coords, half_c, "pe_shift", dtype=trt.float32
    )
    normed = ctx.elem(trt.ElementWiseOperation.PROD, shifted, inv_img, "pe_norm", dtype=trt.float32)
    centered = ctx.elem(
        trt.ElementWiseOperation.SUB,
        ctx.elem(trt.ElementWiseOperation.PROD, normed, two_c, "pe_mul2", dtype=trt.float32),
        one_c,
        "pe_sub1",
        dtype=trt.float32,
    )
    pos_t = ctx.const(pos_matrix.reshape(1, 2, hidden // 2), trt.float32, "pe_gaussian")
    proj = network.add_matrix_multiply(
        centered, trt.MatrixOperation.NONE, pos_t, trt.MatrixOperation.NONE
    )
    proj.name = "pe_proj"
    angles = ctx.elem(
        trt.ElementWiseOperation.PROD, proj.get_output(0), two_pi, "pe_angles", dtype=trt.float32
    )
    sin_t = ctx.unary(trt.UnaryOperation.SIN, angles, "pe_sin")
    cos_t = ctx.unary(trt.UnaryOperation.COS, angles, "pe_cos")
    pe_concat = network.add_concatenation([sin_t, cos_t])
    pe_concat.axis = 2
    pe_concat.name = "pe_sincos"
    pe = pe_concat.get_output(0)

    # Vectorized label embedding lookup without ScatterND:
    #   label in {0, 1, 2, 3} -> pe + point_embed[label]
    #   label == -1           -> not_a_point_embed
    #   label == -10          -> 0
    zero_i32 = ctx.const(np.full((1, 1), 0, dtype=np.int32), trt.int32)
    three_i32 = ctx.const(
        np.full((1, 1), config.num_point_embeddings - 1, dtype=np.int32), trt.int32
    )
    clamped_low = ctx.elem(trt.ElementWiseOperation.MAX, point_labels, zero_i32, "lbl_clamp_lo")
    clamped_idx = ctx.elem(trt.ElementWiseOperation.MIN, clamped_low, three_i32, "lbl_clamp_hi")
    pt_table = ctx.const(point_embed_w, trt.float32, "point_embed_table")
    gathered = network.add_gather(pt_table, clamped_idx, axis=0)
    gathered.name = "point_embed_gather"
    point_with_pe = ctx.elem(
        trt.ElementWiseOperation.SUM, pe, gathered.get_output(0), "point_plus_pe", dtype=trt.float32
    )

    neg1_i32 = ctx.const(np.full((1, 1), -1, dtype=np.int32), trt.int32)
    is_not_pt = ctx.elem(trt.ElementWiseOperation.EQUAL, point_labels, neg1_i32, "is_not_a_point")
    is_not_pt_3d = ctx.reshape(is_not_pt, (1, -1, 1), "is_not_a_point_3d")
    not_pt_t = ctx.const(not_a_point_w.reshape(1, 1, hidden), trt.float32, "not_a_point_embed")
    sel_not_pt = network.add_select(is_not_pt_3d, not_pt_t, point_with_pe)
    sel_not_pt.name = "select_not_a_point"

    pad_i32 = ctx.const(np.full((1, 1), config.point_pad_value, dtype=np.int32), trt.int32)
    is_pad = ctx.elem(trt.ElementWiseOperation.EQUAL, point_labels, pad_i32, "is_pad_point")
    is_pad_3d = ctx.reshape(is_pad, (1, -1, 1), "is_pad_point_3d")
    zero_emb = ctx.const(
        np.zeros((1, 1, hidden), dtype=np.float32), trt.float32, "zero_point_embed"
    )
    sel_pad = network.add_select(is_pad_3d, zero_emb, sel_not_pt.get_output(0))
    sel_pad.name = "select_pad_point"
    sparse_embeddings = sel_pad.get_output(0)

    out_tokens_t = ctx.const(output_tokens_w, trt.float32, "output_tokens")
    tokens_concat = network.add_concatenation([out_tokens_t, sparse_embeddings])
    tokens_concat.axis = 1
    tokens_concat.name = "concat_decoder_tokens"
    tokens = tokens_concat.get_output(0)  # [1, 6 + M, 256]

    # Dynamic token count tensor shape [1] for attention head reshapes
    tokens_shape = network.add_shape(tokens)
    tokens_shape.name = "tokens_shape"
    tok_len = network.add_slice(tokens_shape.get_output(0), (1,), (1,), (1,))
    tok_len.name = "tokens_len"
    tok_len_t = tok_len.get_output(0)

    # Dense image embeddings + positional encoding
    no_mask_t = ctx.const(no_mask_embed_w, trt.float32, "no_mask_embed")
    src_4d = ctx.elem(
        trt.ElementWiseOperation.SUM, emb2, no_mask_t, "add_no_mask_embed", dtype=trt.float32
    )
    src_flat = ctx.reshape(src_4d, (1, hidden, spatial_tokens), "src_flat")
    keys = ctx.transpose(src_flat, (0, 2, 1), "src_tokens")  # [1, 4096, 256]

    pos_flat = image_pe_w.reshape(1, hidden, spatial_tokens).transpose(0, 2, 1)
    pos_src = ctx.const(pos_flat, trt.float32, "image_pe_tokens")  # [1, 4096, 256]

    # --- TwoWayTransformer (2 layers + final cross attention) ---
    queries = tokens
    for layer_idx in range(config.num_decoder_layers):
        lp = f"/mask_decoder/transformer/layers.{layer_idx}"
        lpd = f"mask_decoder.transformer.layers.{layer_idx}"

        if layer_idx == 0:
            sa = _decoder_attention(
                ctx,
                archive,
                queries,
                queries,
                queries,
                prefix=f"{lp}/self_attn",
                hidden_size=hidden,
                internal_dim=hidden,
                num_heads=num_heads,
                q_len_tensor=tok_len_t,
                k_len_tensor=tok_len_t,
                static_q_len=None,
                static_k_len=None,
            )
            queries = sa
        else:
            q_pe = ctx.elem(
                trt.ElementWiseOperation.SUM, queries, tokens, f"{lpd}.sa_qpe", dtype=trt.float32
            )
            sa = _decoder_attention(
                ctx,
                archive,
                q_pe,
                q_pe,
                queries,
                prefix=f"{lp}/self_attn",
                hidden_size=hidden,
                internal_dim=hidden,
                num_heads=num_heads,
                q_len_tensor=tok_len_t,
                k_len_tensor=tok_len_t,
                static_q_len=None,
                static_k_len=None,
            )
            queries = ctx.elem(
                trt.ElementWiseOperation.SUM, queries, sa, f"{lpd}.sa_res", dtype=trt.float32
            )
        queries = ctx.layer_norm_fp32(
            queries,
            archive.named(f"{lpd}.layer_norm1.weight", (hidden,)),
            archive.named(f"{lpd}.layer_norm1.bias", (hidden,)),
            TRANSFORMER_LAYER_NORM_EPS,
            f"{lpd}.ln1",
        )

        # Cross-attention: tokens -> image
        q_pe = ctx.elem(
            trt.ElementWiseOperation.SUM, queries, tokens, f"{lpd}.t2i_qpe", dtype=trt.float32
        )
        k_pe = ctx.elem(
            trt.ElementWiseOperation.SUM, keys, pos_src, f"{lpd}.t2i_kpe", dtype=trt.float32
        )
        t2i = _decoder_attention(
            ctx,
            archive,
            q_pe,
            k_pe,
            keys,
            prefix=f"{lp}/cross_attn_token_to_image",
            hidden_size=hidden,
            internal_dim=cross_dim,
            num_heads=num_heads,
            q_len_tensor=tok_len_t,
            k_len_tensor=None,
            static_q_len=None,
            static_k_len=spatial_tokens,
        )
        queries = ctx.elem(
            trt.ElementWiseOperation.SUM, queries, t2i, f"{lpd}.t2i_res", dtype=trt.float32
        )
        queries = ctx.layer_norm_fp32(
            queries,
            archive.named(f"{lpd}.layer_norm2.weight", (hidden,)),
            archive.named(f"{lpd}.layer_norm2.bias", (hidden,)),
            TRANSFORMER_LAYER_NORM_EPS,
            f"{lpd}.ln2",
        )

        # MLP block (ReLU)
        mlp_w1 = archive.node_parameter(
            f"{lp}/mlp/proj_in/MatMul", 1, (hidden, config.mlp_dim), operation="MatMul"
        )
        mlp_b1 = archive.named(f"{lpd}.mlp.proj_in.bias", (config.mlp_dim,))
        mlp_w2 = archive.node_parameter(
            f"{lp}/mlp/proj_out/MatMul", 1, (config.mlp_dim, hidden), operation="MatMul"
        )
        mlp_b2 = archive.named(f"{lpd}.mlp.proj_out.bias", (hidden,))
        mlp_h = ctx.activation(
            trt.ActivationType.RELU,
            ctx.linear(queries, mlp_w1, mlp_b1, f"{lpd}.mlp.in"),
            f"{lpd}.mlp.relu",
        )
        mlp_out = ctx.linear(mlp_h, mlp_w2, mlp_b2, f"{lpd}.mlp.out")
        queries = ctx.elem(
            trt.ElementWiseOperation.SUM, queries, mlp_out, f"{lpd}.mlp_res", dtype=trt.float32
        )
        queries = ctx.layer_norm_fp32(
            queries,
            archive.named(f"{lpd}.layer_norm3.weight", (hidden,)),
            archive.named(f"{lpd}.layer_norm3.bias", (hidden,)),
            TRANSFORMER_LAYER_NORM_EPS,
            f"{lpd}.ln3",
        )

        # Cross-attention: image -> tokens
        q_pe = ctx.elem(
            trt.ElementWiseOperation.SUM, queries, tokens, f"{lpd}.i2t_qpe", dtype=trt.float32
        )
        k_pe = ctx.elem(
            trt.ElementWiseOperation.SUM, keys, pos_src, f"{lpd}.i2t_kpe", dtype=trt.float32
        )
        i2t = _decoder_attention(
            ctx,
            archive,
            k_pe,
            q_pe,
            queries,
            prefix=f"{lp}/cross_attn_image_to_token",
            hidden_size=hidden,
            internal_dim=cross_dim,
            num_heads=num_heads,
            q_len_tensor=None,
            k_len_tensor=tok_len_t,
            static_q_len=spatial_tokens,
            static_k_len=None,
        )
        keys = ctx.elem(
            trt.ElementWiseOperation.SUM, keys, i2t, f"{lpd}.i2t_res", dtype=trt.float32
        )
        keys = ctx.layer_norm_fp32(
            keys,
            archive.named(f"{lpd}.layer_norm4.weight", (hidden,)),
            archive.named(f"{lpd}.layer_norm4.bias", (hidden,)),
            TRANSFORMER_LAYER_NORM_EPS,
            f"{lpd}.ln4",
        )

    # Final attention: tokens -> image
    q_pe = ctx.elem(
        trt.ElementWiseOperation.SUM, queries, tokens, "final_t2i_qpe", dtype=trt.float32
    )
    k_pe = ctx.elem(trt.ElementWiseOperation.SUM, keys, pos_src, "final_t2i_kpe", dtype=trt.float32)
    final_attn = _decoder_attention(
        ctx,
        archive,
        q_pe,
        k_pe,
        keys,
        prefix="/mask_decoder/transformer/final_attn_token_to_image",
        hidden_size=hidden,
        internal_dim=cross_dim,
        num_heads=num_heads,
        q_len_tensor=tok_len_t,
        k_len_tensor=None,
        static_q_len=None,
        static_k_len=spatial_tokens,
    )
    queries = ctx.elem(
        trt.ElementWiseOperation.SUM, queries, final_attn, "final_t2i_res", dtype=trt.float32
    )
    queries = ctx.layer_norm_fp32(
        queries,
        archive.named("mask_decoder.transformer.layer_norm_final_attn.weight", (hidden,)),
        archive.named("mask_decoder.transformer.layer_norm_final_attn.bias", (hidden,)),
        TRANSFORMER_LAYER_NORM_EPS,
        "final_ln",
    )

    # --- Output Upscaling (64x64 -> 128x128 -> 256x256 with high-res skips) ---
    src_img = ctx.reshape(
        ctx.transpose(keys, (0, 2, 1), "keys_chw"), (1, hidden, grid, grid), "keys_grid"
    )
    up1 = ctx.deconv2d(
        src_img,
        archive.named("mask_decoder.upscale_conv1.weight", (hidden, 64, 2, 2)),
        archive.named("mask_decoder.upscale_conv1.bias", (64,)),
        stride=(2, 2),
        name="upscale_conv1",
    )
    up1 = ctx.elem(trt.ElementWiseOperation.SUM, up1, emb1, "upscale_skip1", dtype=trt.float32)
    up1_nhwc = ctx.transpose(up1, (0, 2, 3, 1), "upscale_ln_in")
    up1_ln = ctx.layer_norm_fp32(
        up1_nhwc,
        archive.named("mask_decoder.upscale_layer_norm.weight", (64,)),
        archive.named("mask_decoder.upscale_layer_norm.bias", (64,)),
        UPSCALE_LAYER_NORM_EPS,
        "upscale_ln",
    )
    up1_nchw = ctx.transpose(up1_ln, (0, 3, 1, 2), "upscale_ln_out")
    up1_act = ctx.gelu_fp32(up1_nchw, "upscale_gelu1")

    up2 = ctx.deconv2d(
        up1_act,
        archive.named("mask_decoder.upscale_conv2.weight", (64, 32, 2, 2)),
        archive.named("mask_decoder.upscale_conv2.bias", (32,)),
        stride=(2, 2),
        name="upscale_conv2",
    )
    up2 = ctx.elem(trt.ElementWiseOperation.SUM, up2, emb0, "upscale_skip0", dtype=trt.float32)
    up2_act = ctx.gelu_fp32(up2, "upscale_gelu2")  # [1, 32, 256, 256] FP32

    # --- Prediction Heads (FP32 for logits & sigmoid) ---
    obj_tok = network.add_slice(queries, (0, 0, 0), (1, 1, hidden), (1, 1, 1)).get_output(0)
    iou_tok = network.add_slice(queries, (0, 1, 0), (1, 1, hidden), (1, 1, 1)).get_output(0)

    # Multimask outputs correspond to mask tokens 1, 2, 3 (indices 3, 4, 5 in `queries`, i.e., slice 1:4 of the 4 mask heads).
    hyper_outs: list[trt.ITensor] = []
    for k in range(1, 1 + config.num_multimask_outputs):
        mask_tok = network.add_slice(queries, (0, 2 + k, 0), (1, 1, hidden), (1, 1, 1)).get_output(
            0
        )
        h_k = _mlp3(
            ctx,
            archive,
            mask_tok,
            prefix=f"/mask_decoder/output_hypernetworks_mlps.{k}",
            in_dim=hidden,
            hidden_dim=hidden,
            out_dim=32,
            force_fp32=True,
        )
        hyper_outs.append(h_k)
    hyper_cat = network.add_concatenation(hyper_outs)
    hyper_cat.axis = 1
    hyper_cat.name = "hyper_concat"  # [1, 3, 32] FP32

    up2_flat = ctx.reshape(
        up2_act, (1, 32, config.low_res_mask_size * config.low_res_mask_size), "up2_flat"
    )
    masks_mm = network.add_matrix_multiply(
        hyper_cat.get_output(0), trt.MatrixOperation.NONE, up2_flat, trt.MatrixOperation.NONE
    )
    masks_mm.name = "masks_dot"
    pred_masks = ctx.reshape(
        masks_mm.get_output(0),
        (1, config.num_multimask_outputs, config.low_res_mask_size, config.low_res_mask_size),
        "pred_masks_reshape",
    )
    pred_masks = ctx.cast(pred_masks, trt.float32, "pred_masks_f32")
    pred_masks.name = "pred_masks"
    network.mark_output(pred_masks)

    iou_logits = _mlp3(
        ctx,
        archive,
        iou_tok,
        prefix="/mask_decoder/iou_prediction_head",
        in_dim=hidden,
        hidden_dim=config.iou_head_hidden_dim,
        out_dim=1 + config.num_multimask_outputs,
        force_fp32=True,
    )
    iou_prob = ctx.activation(trt.ActivationType.SIGMOID, iou_logits, "iou_sigmoid")
    iou_slice = network.add_slice(
        iou_prob, (0, 0, 1), (1, 1, config.num_multimask_outputs), (1, 1, 1)
    )
    iou_scores = ctx.reshape(
        iou_slice.get_output(0), (1, config.num_multimask_outputs), "iou_scores_reshape"
    )
    iou_scores = ctx.cast(iou_scores, trt.float32, "iou_scores_f32")
    iou_scores.name = "iou_scores"
    network.mark_output(iou_scores)

    obj_logits_3d = _mlp3(
        ctx,
        archive,
        obj_tok,
        prefix="/mask_decoder/pred_obj_score_head",
        in_dim=hidden,
        hidden_dim=hidden,
        out_dim=1,
        force_fp32=True,
    )
    obj_logits = ctx.reshape(obj_logits_3d, (1, 1), "object_score_logits_reshape")
    obj_logits = ctx.cast(obj_logits, trt.float32, "object_score_logits_f32")
    obj_logits.name = "object_score_logits"
    network.mark_output(obj_logits)

    return ctx


def _build_serialized_engine(
    builder: trt.Builder,
    network: trt.INetworkDefinition,
    precision: str,
    profile: trt.IOptimizationProfile | None = None,
) -> bytes:
    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = 3
    if precision == "fp32":
        cfg.clear_flag(trt.BuilderFlag.TF32)
    if profile is not None:
        cfg.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize EdgeTAM engine")
    return bytes(plan)


def build_vision_encoder_engine(
    archive: OnnxArchive,
    config: EdgeTamConfig,
    precision: str,
    verbose: bool = False,
) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ctx = populate_vision_encoder_network(network, archive, config, precision)
    if verbose:
        print(
            f"[trtmc build] Building EdgeTAM vision encoder (image={config.image_size}, precision={precision})",
            file=sys.stderr,
        )
    plan = _build_serialized_engine(builder, network, precision)
    del ctx
    return plan


def build_mask_decoder_engine(
    archive: OnnxArchive,
    config: EdgeTamConfig,
    precision: str,
    verbose: bool = False,
) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ctx = populate_mask_decoder_network(network, archive, config, precision)
    profile = builder.create_optimization_profile()
    max_pts = config.max_prompt_points
    opt_pts = min(4, max_pts)
    profile.set_shape("point_coords", (1, 1, 2), (1, opt_pts, 2), (1, max_pts, 2))
    profile.set_shape("point_labels", (1, 1), (1, opt_pts), (1, max_pts))
    if verbose:
        print(
            f"[trtmc build] Building EdgeTAM mask decoder (max_points={max_pts}, precision={precision})",
            file=sys.stderr,
        )
    plan = _build_serialized_engine(builder, network, precision, profile=profile)
    del ctx
    return plan
