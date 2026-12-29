# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SigLIP vision tower with the legacy Pi 0 resize and float32 arithmetic."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from . import graph
from .checkpoint import require

WIDTH = 1152
DEPTH = 27
HEADS = 16
HEAD_DIM = 72
PATCH = 14
IMAGE_SIZE = 224
TOKENS = (IMAGE_SIZE // PATCH) ** 2
LN_EPS = 1e-6
PROJECTION = 2048

_ROOT = "paligemma.model.vision_tower.vision_model."


def _normalise_pixels(network, pixels, height, width):
    """Resize by the longest edge and pad on the top and left before rescaling."""
    batch = int(pixels.shape[0])
    ratio = max(height, width) / IMAGE_SIZE
    resized_height = int(height / ratio)
    resized_width = int(width / ratio)
    x = pixels
    if (height, width) != (IMAGE_SIZE, IMAGE_SIZE):
        resize = network.add_resize(x)
        resize.shape = (batch, 3, resized_height, resized_width)
        resize.resize_mode = trt.InterpolationMode.LINEAR
        resize.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
        x = resize.get_output(0)
    top, left = IMAGE_SIZE - resized_height, IMAGE_SIZE - resized_width
    if top:
        rows = graph.const(network, np.zeros((batch, 3, top, resized_width), dtype=np.float32))
        x = graph.concat(network, [rows, x], 2)
    if left:
        columns = graph.const(network, np.zeros((batch, 3, IMAGE_SIZE, left), dtype=np.float32))
        x = graph.concat(network, [columns, x], 3)
    return graph.sub(network, graph.mul(network, x, graph.scalar(network, 2.0, 4)), graph.scalar(network, 1.0, 4))


def build_vision(network, pixels, weights, *, height, width, dtype=trt.float32):
    """Return image tokens ``[N, 256, 2048]`` for float32 ``pixels[N, 3, H, W]``."""
    batch = int(pixels.shape[0])
    x = _normalise_pixels(network, pixels, height, width)

    kernel = require(weights, _ROOT + "embeddings.patch_embedding.weight", (WIDTH, 3, PATCH, PATCH))
    bias = require(weights, _ROOT + "embeddings.patch_embedding.bias", (WIDTH,))
    conv = network.add_convolution_nd(x, WIDTH, (PATCH, PATCH), trt.Weights(kernel), trt.Weights(bias))
    conv.stride_nd = (PATCH, PATCH)
    patches = graph.shuffle(network, conv.get_output(0), reshape=(batch, WIDTH, TOKENS), second=(0, 2, 1))
    position = require(weights, _ROOT + "embeddings.position_embedding.weight", (TOKENS, WIDTH))
    h = graph.add(network, patches, graph.const(network, position.reshape(1, TOKENS, WIDTH)))

    def normed(t, name):
        return graph.layer_norm(network, t, weights[name + ".weight"], weights[name + ".bias"], LN_EPS)

    for index in range(DEPTH):
        p = f"{_ROOT}encoder.layers.{index}."
        norm = normed(h, p + "layer_norm1")
        q = graph.linear(network, norm, weights[p + "self_attn.q_proj.weight"], weights[p + "self_attn.q_proj.bias"], dtype=dtype)
        k = graph.linear(network, norm, weights[p + "self_attn.k_proj.weight"], weights[p + "self_attn.k_proj.bias"], dtype=dtype)
        v = graph.linear(network, norm, weights[p + "self_attn.v_proj.weight"], weights[p + "self_attn.v_proj.bias"], dtype=dtype)
        context = graph.attention_mha(network, q, k, v, heads=HEADS, head_dim=HEAD_DIM, dtype=dtype)
        h = graph.add(network, h, graph.linear(
            network, context, weights[p + "self_attn.out_proj.weight"], weights[p + "self_attn.out_proj.bias"], dtype=dtype))
        norm = normed(h, p + "layer_norm2")
        hidden = graph.gelu_tanh(network, graph.linear(
            network, norm, weights[p + "mlp.fc1.weight"], weights[p + "mlp.fc1.bias"], dtype=dtype))
        h = graph.add(network, h, graph.linear(network, hidden, weights[p + "mlp.fc2.weight"], weights[p + "mlp.fc2.bias"], dtype=dtype))

    h = normed(h, _ROOT + "post_layernorm")
    projector = "paligemma.model.multi_modal_projector.linear."
    kernel = require(weights, projector + "weight", (PROJECTION, WIDTH))
    bias = require(weights, projector + "bias", (PROJECTION,))
    return graph.linear(network, h, kernel, bias, dtype=dtype)
