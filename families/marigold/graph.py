# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT layers for the Marigold appearance UNet and VAE.

Every helper builds its constants in the type of its input tensor: an fp16 input gives fp16
weights and an fp16 layer, an FP32 input FP32 ones.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt


def _retype(network, tensor, target):
    if tensor.dtype == target:
        return tensor
    cast = network.add_cast(tensor, target)
    return cast.get_output(0)


def weight_type(tensor):
    """The numpy type of the constants that a layer reading ``tensor`` uses."""
    return np.float16 if tensor.dtype == trt.float16 else np.float32


def add_constant(network, shape, values, dtype=np.float32):
    weights = trt.Weights(np.ascontiguousarray(values, dtype=dtype))
    return network.add_constant(tuple(shape), weights).get_output(0)


def add_linear(network, inp, weight, bias):
    """Linear over the last axis. ``weight`` is [out_features, in_features]."""
    dtype = weight_type(inp)
    weight = np.asarray(weight)
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if inp.shape[-1] != in_features or (bias is not None and bias.shape != (out_features,)):
        raise ValueError("Invalid linear weight or bias shape")
    rank = len(tuple(inp.shape))
    rhs_shape = (1,) * (rank - 2) + (in_features, out_features)
    rhs = add_constant(network, rhs_shape, weight.T.reshape(rhs_shape), dtype=dtype)
    product = network.add_matrix_multiply(
        inp, trt.MatrixOperation.NONE, _retype(network, rhs, inp.dtype), trt.MatrixOperation.NONE
    ).get_output(0)
    if bias is None:
        return product
    bias_shape = (1,) * (rank - 1) + (out_features,)
    bias_t = add_constant(network, bias_shape, np.asarray(bias).reshape(bias_shape), dtype=dtype)
    summed = network.add_elementwise(
        product, _retype(network, bias_t, product.dtype), trt.ElementWiseOperation.SUM
    )
    return summed.get_output(0)


def add_layer_norm(network, inp, gamma, beta, eps):
    """Normalize over the last axis, then scale and shift."""
    dtype = weight_type(inp)
    rank = len(tuple(inp.shape))
    axes = 1 << (rank - 1)
    width = int(np.asarray(gamma).size)
    shape = (1,) * (rank - 1) + (width,)
    scale = _retype(
        network, add_constant(network, shape, np.asarray(gamma).reshape(shape), dtype=dtype),
        inp.dtype,
    )
    shift = _retype(
        network, add_constant(network, shape, np.asarray(beta).reshape(shape), dtype=dtype),
        inp.dtype,
    )
    layer = network.add_normalization(inp, scale, shift, axes)
    layer.epsilon = float(eps)
    return layer.get_output(0)


def add_gelu(network, inp):
    """The exact erf GELU that transformers' "gelu" activation uses."""
    return network.add_activation(inp, trt.ActivationType.GELU_ERF).get_output(0)


def add_sum(network, left, right):
    return network.add_elementwise(
        left, _retype(network, right, left.dtype), trt.ElementWiseOperation.SUM
    ).get_output(0)


def split_heads(network, x, tokens, num_heads, head_dim):
    """[1, tokens, hidden] -> [1, heads, tokens, head_dim]."""
    shuffle = network.add_shuffle(x)
    shuffle.reshape_dims = (1, tokens, num_heads, head_dim)
    shuffle.second_transpose = (0, 2, 1, 3)
    return shuffle.get_output(0)


def merge_heads(network, x, tokens, hidden):
    """[1, heads, tokens, head_dim] -> [1, tokens, hidden]."""
    shuffle = network.add_shuffle(x)
    shuffle.first_transpose = (0, 2, 1, 3)
    shuffle.reshape_dims = (1, tokens, hidden)
    return shuffle.get_output(0)


def add_attention(network, query, key, value, scale):
    """Softmax(QK^T * scale) V over the token axis of a 4-D [1,H,T,D] layout."""
    scale_t = _retype(
        network, add_constant(network, (1, 1, 1, 1), np.array([scale], dtype=np.float32)),
        query.dtype,
    )
    query = network.add_elementwise(query, scale_t, trt.ElementWiseOperation.PROD).get_output(0)
    scores = network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    softmax = network.add_softmax(scores)
    softmax.axes = 1 << 3
    return network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
    ).get_output(0)


def add_conv2d(network, inp, weight, bias, stride=(1, 1), padding=(0, 0), post_padding=None):
    """2-D convolution. ``weight`` is [out, in, kh, kw]."""
    dtype = weight_type(inp)
    weight = np.asarray(weight)
    out_channels, input_channels, kernel_h, kernel_w = (int(v) for v in weight.shape)
    if inp.shape[1] != input_channels or (bias is not None and bias.shape != (out_channels,)):
        raise ValueError("Invalid convolution weight or bias shape")
    conv = network.add_convolution_nd(
        inp, out_channels, (kernel_h, kernel_w),
        trt.Weights(np.ascontiguousarray(weight, dtype=dtype)),
        trt.Weights(np.ascontiguousarray(bias, dtype=dtype)) if bias is not None
        else trt.Weights(),
    )
    conv.stride_nd = stride
    conv.pre_padding = padding
    conv.post_padding = padding if post_padding is None else post_padding
    return conv.get_output(0)


def add_group_norm(network, inp, gamma, beta, groups: int, eps: float):
    """GroupNorm over [N, C, H, W]: normalize within channel groups, then scale and shift."""
    dtype = weight_type(inp)
    shape = tuple(int(v) for v in inp.shape)
    channels = shape[1]
    if channels % groups:
        raise ValueError(f"group norm needs {groups} to divide {channels} channels")
    grouped = network.add_shuffle(inp)
    grouped.reshape_dims = (shape[0], groups, channels // groups, shape[2], shape[3])
    # Normalize over the channel-in-group, height and width axes.
    axes = (1 << 2) | (1 << 3) | (1 << 4)
    ones = add_constant(network, (1, groups, 1, 1, 1), np.ones((1, groups, 1, 1, 1)), dtype=dtype)
    zeros = add_constant(network, (1, groups, 1, 1, 1), np.zeros((1, groups, 1, 1, 1)), dtype=dtype)
    layer = network.add_normalization(
        grouped.get_output(0), _retype(network, ones, inp.dtype),
        _retype(network, zeros, inp.dtype), axes)
    layer.epsilon = float(eps)
    restored = network.add_shuffle(layer.get_output(0))
    restored.reshape_dims = shape
    scaled = restored.get_output(0)

    weight_shape = (1, channels, 1, 1)
    scale = _retype(network, add_constant(
        network, weight_shape, np.asarray(gamma).reshape(weight_shape), dtype=dtype), scaled.dtype)
    shift = _retype(network, add_constant(
        network, weight_shape, np.asarray(beta).reshape(weight_shape), dtype=dtype), scaled.dtype)
    scaled = network.add_elementwise(
        scaled, scale, trt.ElementWiseOperation.PROD).get_output(0)
    return network.add_elementwise(
        scaled, shift, trt.ElementWiseOperation.SUM).get_output(0)


def add_silu(network, inp):
    """x * sigmoid(x)."""
    gate = network.add_activation(inp, trt.ActivationType.SIGMOID).get_output(0)
    return network.add_elementwise(inp, gate, trt.ElementWiseOperation.PROD).get_output(0)


def gate_projection(network, projected):
    """Split a projected [..., 2 * width] tensor into value and gate and return value * gelu(gate)."""
    width = int(tuple(projected.shape)[-1]) // 2
    rank = len(tuple(projected.shape))
    start = (0,) * rank
    size = tuple(int(v) for v in projected.shape[:-1]) + (width,)
    stride = (1,) * rank
    value = network.add_slice(projected, start, size, stride).get_output(0)
    gate_start = (0,) * (rank - 1) + (width,)
    gate = network.add_slice(projected, gate_start, size, stride).get_output(0)
    return network.add_elementwise(
        value, add_gelu(network, gate), trt.ElementWiseOperation.PROD).get_output(0)


def concat(network, tensors, axis: int):
    layer = network.add_concatenation(list(tensors))
    layer.axis = axis
    return layer.get_output(0)


def spatial_to_tokens(network, x):
    """[1, C, H, W] -> [1, H*W, C] for the transformer blocks."""
    shape = tuple(int(v) for v in x.shape)
    shuffle = network.add_shuffle(x)
    shuffle.first_transpose = (0, 2, 3, 1)
    shuffle.reshape_dims = (shape[0], shape[2] * shape[3], shape[1])
    return shuffle.get_output(0)


def tokens_to_spatial(network, x, height: int, width: int):
    """[1, H*W, C] -> [1, C, H, W]."""
    shape = tuple(int(v) for v in x.shape)
    shuffle = network.add_shuffle(x)
    shuffle.reshape_dims = (shape[0], height, width, shape[2])
    shuffle.second_transpose = (0, 3, 1, 2)
    return shuffle.get_output(0)


def add_resize_nearest(network, inp, target):
    """Nearest-neighbour resize, which is what diffusers' Upsample2D uses."""
    resize = network.add_resize(inp)
    resize.resize_mode = trt.InterpolationMode.NEAREST
    shape = tuple(int(v) for v in inp.shape)
    resize.shape = (shape[0], shape[1], int(target[0]), int(target[1]))
    return resize.get_output(0)
