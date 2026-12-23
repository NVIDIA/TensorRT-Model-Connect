# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy geometry helpers and TensorRT FP32 / FP16 graph primitives for OmDet-Turbo."""

from __future__ import annotations

import math

import numpy as np

# Invalid anchor positions outside (0.01, 0.99) carry +inf in PyTorch; in FP32
# sigmoid(x) == 1.0 exactly for x >= 17, so 1e4 saturates sigmoid identically
# without injecting non-finite constants into TensorRT.
INVALID_ANCHOR_SENTINEL = 1.0e4
COSINE_LOGIT_SCALE = 1.0 / 0.07
COSINE_NORM_EPS = 1.0e-12
INVERSE_SIGMOID_EPS = 1.0e-5


def fold_batch_norm(
    weight: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d into a bias-free Conv2d in FP64 before casting to FP32."""
    w64 = np.asarray(weight, dtype=np.float64)
    g64 = np.asarray(gamma, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)
    m64 = np.asarray(mean, dtype=np.float64)
    v64 = np.asarray(variance, dtype=np.float64)
    if not (
        np.isfinite(w64).all()
        and np.isfinite(g64).all()
        and np.isfinite(b64).all()
        and np.isfinite(m64).all()
        and np.isfinite(v64).all()
    ):
        raise ValueError("Non-finite Conv/BatchNorm parameters in OmDet-Turbo checkpoint")
    if (v64 < 0.0).any():
        raise ValueError("Negative BatchNorm running_var in OmDet-Turbo checkpoint")
    scale = g64 / np.sqrt(v64 + float(eps))
    folded = (w64 * scale.reshape(-1, 1, 1, 1)).astype(np.float32)
    bias = (b64 - m64 * scale).astype(np.float32)
    if not (np.isfinite(folded).all() and np.isfinite(bias).all()):
        raise ValueError("BatchNorm folding overflowed FP32")
    return np.ascontiguousarray(folded), np.ascontiguousarray(bias)


def sine_position_embedding(
    height: int,
    width: int,
    embed_dim: int = 256,
    temperature: float = 10000.0,
) -> np.ndarray:
    """2D sine-cosine position embedding matching OmDetTurboHybridEncoder."""
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4")
    pos_dim = embed_dim // 4
    omega = np.arange(pos_dim, dtype=np.float64) / float(pos_dim)
    omega = 1.0 / (float(temperature) ** omega)
    grid_w, grid_h = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
        indexing="ij",
    )
    out_w = grid_w.reshape(-1, 1) * omega.reshape(1, -1)
    out_h = grid_h.reshape(-1, 1) * omega.reshape(1, -1)
    emb = np.concatenate([np.sin(out_w), np.cos(out_w), np.sin(out_h), np.cos(out_h)], axis=1)
    return np.ascontiguousarray(emb.reshape(1, height * width, embed_dim).astype(np.float32))


def build_anchors(
    shapes: list[tuple[int, int]],
    *,
    grid_size: float = 0.05,
    eps: float = 1.0e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate anchor logits and validity mask matching OmDetTurboDecoder.generate_anchors."""
    levels = []
    for level, (height, width) in enumerate(shapes):
        grid_y, grid_x = np.meshgrid(
            np.arange(height, dtype=np.float64),
            np.arange(width, dtype=np.float64),
            indexing="ij",
        )
        centers = np.stack([grid_x, grid_y], axis=-1).reshape(1, height * width, 2)
        centers = (centers + 0.5) / np.array([float(width), float(height)], dtype=np.float64)
        wh = np.ones_like(centers) * float(grid_size) * (2.0**level)
        levels.append(np.concatenate([centers, wh], axis=-1))
    anchors = np.concatenate(levels, axis=1)
    valid_mask = ((anchors > eps) & (anchors < 1.0 - eps)).all(axis=-1, keepdims=True)
    safe = np.clip(anchors, eps, 1.0 - eps)
    logits = np.log(safe / (1.0 - safe))
    anchors_out = np.where(valid_mask, logits, INVALID_ANCHOR_SENTINEL).astype(np.float32)
    return np.ascontiguousarray(anchors_out), np.ascontiguousarray(valid_mask.astype(np.bool_))


def relative_position_index(window_size: int) -> np.ndarray:
    """Pairwise relative position index table for a square Swin window."""
    coords_h = np.arange(window_size, dtype=np.int64)
    coords_w = np.arange(window_size, dtype=np.int64)
    grid_h, grid_w = np.meshgrid(coords_h, coords_w, indexing="ij")
    coords = np.stack([grid_h, grid_w], axis=0).reshape(2, -1)
    rel = coords[:, :, None] - coords[:, None, :]
    rel = np.transpose(rel, (1, 2, 0)).copy()
    rel[:, :, 0] += window_size - 1
    rel[:, :, 1] += window_size - 1
    rel[:, :, 0] *= 2 * window_size - 1
    return np.ascontiguousarray(rel.sum(axis=-1))


def shifted_window_mask(padded_h: int, padded_w: int, window_size: int, shift_size: int) -> np.ndarray:
    """Additive SW-MSA mask (-100 / 0) matching timm SwinTransformerBlock.get_attn_mask."""
    img_mask = np.zeros((padded_h, padded_w), dtype=np.int32)
    h_slices = ((0, padded_h - window_size), (padded_h - window_size, padded_h - shift_size), (padded_h - shift_size, padded_h))
    w_slices = ((0, padded_w - window_size), (padded_w - window_size, padded_w - shift_size), (padded_w - shift_size, padded_w))
    cnt = 0
    for h0, h1 in h_slices:
        for w0, w1 in w_slices:
            img_mask[h0:h1, w0:w1] = cnt
            cnt += 1
    win_h = padded_h // window_size
    win_w = padded_w // window_size
    windows = img_mask.reshape(win_h, window_size, win_w, window_size).transpose(0, 2, 1, 3)
    windows = windows.reshape(win_h * win_w, window_size * window_size)
    diff = windows[:, None, :] - windows[:, :, None]
    return np.ascontiguousarray(np.where(diff != 0, -100.0, 0.0).astype(np.float32))


FP16_MAX = float(np.finfo(np.float16).max)


class Graph:
    """Thin TensorRT builder wrapper retaining weight buffers for the build lifetime.

    ``dtype`` is the activation and weight type of the graph (FP32 or FP16).
    LayerNorm statistics always run in FP32.
    """

    def __init__(self, network, dtype=np.float32):
        self.network = network
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
            raise ValueError(f"Unsupported OmDet-Turbo graph dtype: {self.dtype}")
        self._keepalive: list[np.ndarray] = []

    def _float_array(self, values, dtype) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        if np.dtype(dtype) == np.float16:
            # Saturate masks and sentinels to the finite FP16 range.
            arr = np.clip(arr, -FP16_MAX, FP16_MAX)
        return arr.astype(dtype)

    def constant(self, values, shape: tuple[int, ...] | None = None, dtype=None):
        dtype = self.dtype if dtype is None else np.dtype(dtype)
        if dtype in (np.float32, np.float16):
            arr = np.ascontiguousarray(self._float_array(values, dtype))
        else:
            arr = np.ascontiguousarray(np.asarray(values, dtype=dtype))
        if shape is not None:
            arr = np.ascontiguousarray(arr.reshape(shape))
        self._keepalive.append(arr)
        return self.network.add_constant(arr.shape, arr).get_output(0)

    def scalar(self, value: float, rank: int, dtype=None):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), dtype=dtype)

    def cast(self, x, dtype):
        """Cast ``x`` to the NumPy float ``dtype`` (no layer when it already matches)."""
        import tensorrt as trt

        target = trt.float16 if np.dtype(dtype) == np.float16 else trt.float32
        if x.dtype == target:
            return x
        return self.network.add_cast(x, target).get_output(0)

    def to_compute(self, x):
        return self.cast(x, self.dtype)

    def binary(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, _elem_op("SUM"))

    def sub(self, left, right):
        return self.binary(left, right, _elem_op("SUB"))

    def mul(self, left, right):
        return self.binary(left, right, _elem_op("PROD"))

    def div(self, left, right):
        return self.binary(left, right, _elem_op("DIV"))

    def maximum(self, left, right):
        return self.binary(left, right, _elem_op("MAX"))

    def minimum(self, left, right):
        return self.binary(left, right, _elem_op("MIN"))

    def unary(self, x, op):
        return self.network.add_unary(x, op).get_output(0)

    def reduce(self, x, op, axis: int, *, keep_dims: bool = True):
        return self.network.add_reduce(x, op, 1 << axis, keep_dims).get_output(0)

    def relu(self, x):
        import tensorrt as trt

        return self.network.add_activation(x, trt.ActivationType.RELU).get_output(0)

    def sigmoid(self, x):
        import tensorrt as trt

        return self.network.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)

    def silu(self, x):
        return self.mul(x, self.sigmoid(x))

    def gelu_erf(self, x):
        import tensorrt as trt

        return self.network.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)

    def quick_gelu(self, x):
        rank = len(tuple(x.shape))
        scaled = self.mul(x, self.scalar(1.702, rank))
        return self.mul(x, self.sigmoid(scaled))

    def softmax(self, x, axis: int):
        layer = self.network.add_softmax(x)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def concat(self, tensors: list, axis: int):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def shuffle(self, x, *, first=None, reshape=None, second=None):
        layer = self.network.add_shuffle(x)
        if first is not None:
            layer.first_transpose = tuple(first)
        if reshape is not None:
            layer.reshape_dims = tuple(reshape)
        if second is not None:
            layer.second_transpose = tuple(second)
        return layer.get_output(0)

    def slice(self, x, start: tuple[int, ...], size: tuple[int, ...], stride: tuple[int, ...] | None = None):
        if stride is None:
            stride = (1,) * len(start)
        return self.network.add_slice(x, tuple(start), tuple(size), tuple(stride)).get_output(0)

    def conv2d(self, x, weight: np.ndarray, bias: np.ndarray | None = None, *, stride=(1, 1), padding=(0, 0)):
        import tensorrt as trt

        w = np.ascontiguousarray(self._float_array(weight, self.dtype))
        self._keepalive.append(w)
        if bias is not None:
            b = np.ascontiguousarray(self._float_array(bias, self.dtype))
            self._keepalive.append(b)
            b_weights = trt.Weights(b)
        else:
            b_weights = trt.Weights()
        out_ch, _, kh, kw = w.shape
        layer = self.network.add_convolution_nd(x, int(out_ch), (int(kh), int(kw)), trt.Weights(w), b_weights)
        layer.stride_nd = tuple(int(v) for v in stride)
        layer.padding_nd = tuple(int(v) for v in padding)
        return layer.get_output(0)

    def linear(self, x, weight: np.ndarray, bias: np.ndarray | None = None, *, transpose: bool = True):
        import tensorrt as trt

        rank = len(tuple(x.shape))
        w = np.asarray(weight, dtype=np.float32)
        w_shape = (1,) * (rank - 2) + tuple(w.shape)
        w_const = self.constant(w, w_shape)
        op_b = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        out = self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, w_const, op_b).get_output(0)
        if bias is None:
            return out
        b_shape = (1,) * (rank - 1) + (int(bias.shape[0]),)
        return self.add(out, self.constant(bias, b_shape))

    def matmul(self, left, right, *, transpose_b: bool = False):
        import tensorrt as trt

        op_b = trt.MatrixOperation.TRANSPOSE if transpose_b else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(left, trt.MatrixOperation.NONE, right, op_b).get_output(0)

    def layer_norm(self, x, gamma: np.ndarray, beta: np.ndarray, eps: float):
        import tensorrt as trt

        # Squared deviations can exceed the FP16 range: the statistics run in FP32.
        x = self.cast(x, np.float32)
        rank = len(tuple(x.shape))
        axis = rank - 1
        width = int(gamma.shape[0])
        mean = self.reduce(x, trt.ReduceOperation.AVG, axis, keep_dims=True)
        centered = self.sub(x, mean)
        var = self.reduce(self.mul(centered, centered), trt.ReduceOperation.AVG, axis, keep_dims=True)
        std = self.unary(self.add(var, self.scalar(eps, rank, np.float32)), trt.UnaryOperation.SQRT)
        normed = self.div(centered, std)
        affine_shape = (1,) * (rank - 1) + (width,)
        out = self.add(
            self.mul(normed, self.constant(gamma, affine_shape, np.float32)),
            self.constant(beta, affine_shape, np.float32),
        )
        return self.to_compute(out)

    def resize_nearest(self, x, height: int, width: int):
        import tensorrt as trt

        shape = tuple(int(v) for v in x.shape)
        layer = self.network.add_resize(x)
        layer.shape = (shape[0], shape[1], int(height), int(width))
        layer.resize_mode = trt.InterpolationMode.NEAREST
        return layer.get_output(0)

    def spatial_to_tokens(self, x):
        shape = tuple(int(v) for v in x.shape)
        return self.shuffle(x, reshape=(shape[0], shape[1], shape[2] * shape[3]), second=(0, 2, 1))

    def tokens_to_spatial(self, x, height: int, width: int):
        shape = tuple(int(v) for v in x.shape)
        return self.shuffle(x, first=(0, 2, 1), reshape=(shape[0], shape[2], int(height), int(width)))

    def pad_hwc(self, x, padded_h: int, padded_w: int):
        import tensorrt as trt

        shape = tuple(int(v) for v in x.shape)
        if shape[1] == padded_h and shape[2] == padded_w:
            return x
        layer = self.network.add_slice(x, (0, 0, 0, 0), (shape[0], padded_h, padded_w, shape[3]), (1, 1, 1, 1))
        layer.mode = trt.SampleMode.FILL
        layer.set_input(4, self.constant(np.zeros((1,), dtype=np.float32)))
        return layer.get_output(0)

    def crop_hwc(self, x, height: int, width: int):
        shape = tuple(int(v) for v in x.shape)
        if shape[1] == height and shape[2] == width:
            return x
        return self.slice(x, (0, 0, 0, 0), (shape[0], height, width, shape[3]))

    def roll_hwc(self, x, shift_h: int, shift_w: int):
        if shift_h == 0 and shift_w == 0:
            return x
        shape = tuple(int(v) for v in x.shape)
        height, width = shape[1], shape[2]
        sh = (-shift_h) % height
        sw = (-shift_w) % width

        def split(tensor, axis: int, size: int):
            full = list(int(v) for v in tensor.shape)
            s1 = list(full)
            s1[axis] = size
            first = self.slice(tensor, (0, 0, 0, 0), tuple(s1))
            start = [0, 0, 0, 0]
            start[axis] = size
            s2 = list(full)
            s2[axis] = full[axis] - size
            second = self.slice(tensor, tuple(start), tuple(s2))
            return first, second

        if sh:
            top, bottom = split(x, 1, sh)
            x = self.concat([bottom, top], axis=1)
        if sw:
            left, right = split(x, 2, sw)
            x = self.concat([right, left], axis=2)
        return x

    def safe_unit_vector(self, x, axis: int, eps: float = COSINE_NORM_EPS):
        """Scale-stabilized L2 normalization matching x / max(||x||_2, eps) without squaring overflow."""
        rank = len(tuple(x.shape))
        abs_x = self.unary(x, _unary_op("ABS"))
        max_abs = self.reduce(abs_x, _reduce_op("MAX"), axis, keep_dims=True)
        scale = self.maximum(max_abs, self.scalar(eps, rank))
        scaled = self.div(x, scale)
        sum_sq = self.reduce(self.mul(scaled, scaled), _reduce_op("SUM"), axis, keep_dims=True)
        norm_scaled = self.unary(sum_sq, _unary_op("SQRT"))
        denom = self.maximum(norm_scaled, self.scalar(1.0, rank))
        return self.div(scaled, denom)

    def inverse_sigmoid(self, x, eps: float = INVERSE_SIGMOID_EPS, dtype=None):
        """Clamped inverse sigmoid matching OmDetTurbo _inverse_sigmoid(x, eps=1e-5).

        ``dtype`` is the type of ``x`` (default: the graph dtype).
        """
        rank = len(tuple(x.shape))
        zero = self.scalar(0.0, rank, dtype)
        one = self.scalar(1.0, rank, dtype)
        eps_c = self.scalar(eps, rank, dtype)
        clamped = self.minimum(self.maximum(x, zero), one)
        x1 = self.maximum(clamped, eps_c)
        x2 = self.maximum(self.sub(one, clamped), eps_c)
        return self.unary(self.div(x1, x2), _unary_op("LOG"))

    def cosine_similarity_scaled(self, query_feat, class_proj_nc, *, scale: float = COSINE_LOGIT_SCALE):
        """Compute scale * (norm(query_feat) @ norm(class_proj_nc)^T).

        query_feat: [1, Q, D], class_proj_nc: [1, C, D] -> [1, Q, C].
        """
        a = self.safe_unit_vector(query_feat, axis=2)
        b = self.safe_unit_vector(class_proj_nc, axis=2)
        sim = self.matmul(a, b, transpose_b=True)
        return self.mul(sim, self.scalar(scale, 3))

    def multihead_attention(self, q_in, k_in, v_in, *, num_heads: int, head_dim: int, attn_mask=None):
        """Standard multi-head attention over [B, S, H*D] tensors (supports dynamic B or static)."""
        shape = tuple(int(v) for v in q_in.shape)
        seq_q = shape[1]
        seq_k = int(k_in.shape[1])
        batch = shape[0]
        width = num_heads * head_dim

        def split(t, seq: int):
            return self.shuffle(t, reshape=(batch, seq, num_heads, head_dim), second=(0, 2, 1, 3))

        q = split(q_in, seq_q)
        k = split(k_in, seq_k)
        v = split(v_in, seq_k)
        scores = self.matmul(q, k, transpose_b=True)
        scores = self.mul(scores, self.scalar(1.0 / math.sqrt(head_dim), 4))
        if attn_mask is not None:
            scores = self.add(scores, attn_mask)
        probs = self.softmax(scores, axis=3)
        ctx = self.matmul(probs, v, transpose_b=False)
        return self.shuffle(ctx, first=(0, 2, 1, 3), reshape=(batch, seq_q, width))


def _elem_op(name: str):
    try:
        import tensorrt as trt

        return getattr(trt.ElementWiseOperation, name)
    except ImportError:
        return _OpName(name)


def _unary_op(name: str):
    try:
        import tensorrt as trt

        return getattr(trt.UnaryOperation, name)
    except ImportError:
        return _OpName(name)


def _reduce_op(name: str):
    try:
        import tensorrt as trt

        return getattr(trt.ReduceOperation, name)
    except ImportError:
        return _OpName(name)


class _OpName:
    """Lightweight op tag used only when CPU tests evaluate Graph math without TensorRT."""

    def __init__(self, name: str):
        self.name = name
