# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native DepthPro graph, using Transformers 5.2.0 as the reference for topology."""

import math

import numpy as np
import tensorrt as trt
from safetensors import safe_open

from .checkpoint import load_weight
from .model import GRID_SIDE, HEADS, HIDDEN, IMAGE_SIDE, LAYERS, PATCH_SIDE, PATCH_STRIDE, TAPS

PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def _shape(value):
    return tuple(value.shape)


class _Graph:
    """Network helpers.

    ``dtype`` is the work type of every layer; the layer-norm statistics stay float32 and
    the engine inputs and outputs are float32 in every precision.
    """

    def __init__(self, network, checkpoint, precision="fp32"):
        self.network = network
        self.checkpoint = checkpoint
        self.weights = {}
        self.dtype, self.np_dtype = PRECISIONS[precision]
        # Constants keep raw pointers: hold every host array until serialization.
        self.storage = []

    def weight(self, name, shape):
        if name not in self.weights:
            self.weights[name] = load_weight(self.checkpoint, name, shape)
        if self.weights[name].shape != shape:
            raise ValueError(f"Conflicting shapes for DepthPro tensor {name}")
        return self.weights[name]

    def constant(self, values, shape=None, dtype=None):
        values = np.ascontiguousarray(values, dtype=self.np_dtype if dtype is None else dtype)
        shape = values.shape if shape is None else shape
        values = values.reshape(shape)
        self.storage.append(values)
        return self.network.add_constant(shape, values).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def slice(self, x, starts, sizes):
        return self.network.add_slice(x, starts, sizes, (1,) * len(sizes)).get_output(0)

    def concat(self, xs, axis):
        if len(xs) == 1:
            return xs[0]
        layer = self.network.add_concatenation(xs)
        layer.axis = axis
        return layer.get_output(0)

    def shuffle(self, x, *, shape=None, before=None, after=None):
        layer = self.network.add_shuffle(x)
        if before is not None:
            layer.first_transpose = before
        if shape is not None:
            layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def add(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)

    def activate(self, x, kind=trt.ActivationType.RELU):
        return self.network.add_activation(x, kind).get_output(0)

    def matmul(self, x, y, *, transpose=False):
        y_op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, y_op).get_output(0)

    def linear(self, x, name, width):
        w = self.weight(f"{name}.weight", (width, x.shape[-1]))
        b = self.weight(f"{name}.bias", (width,))
        broadcast = (1,) * (len(x.shape) - 1)
        y = self.matmul(x, self.constant(w, (*broadcast[:-1], *w.shape)), transpose=True)
        return self.add(y, self.constant(b, (*broadcast, width)))

    def norm(self, x, name):
        # Layer-norm statistics stay float32 in every precision.
        shape = (1, 1, HIDDEN)
        scale, bias = (
            self.constant(self.weight(f"{name}.{param}", (HIDDEN,)), shape, np.float32)
            for param in ("weight", "bias")
        )
        layer = self.network.add_normalization(self.cast(x, trt.float32), scale, bias, 1 << 2)
        layer.epsilon = 1e-6
        return self.cast(layer.get_output(0), x.dtype)

    def conv(self, x, name, width, kernel=1, *, stride=1, pad=0, bias=True, transposed=False):
        channels = x.shape[1]
        shape = (channels, width) if transposed else (width, channels)
        w = self.weight(f"{name}.weight", (*shape, kernel, kernel)).astype(self.np_dtype)
        self.storage.append(w)
        if bias:
            b = self.weight(f"{name}.bias", (width,)).astype(self.np_dtype)
            self.storage.append(b)
        else:
            b = trt.Weights(self.dtype)
        add_layer = (
            self.network.add_deconvolution_nd if transposed else self.network.add_convolution_nd
        )
        layer = add_layer(x, width, (kernel, kernel), w, b)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (pad, pad)
        return layer.get_output(0)

    def upsample(self, x, name, width, *, bias=False):
        return self.conv(x, name, width, 2, stride=2, bias=bias, transposed=True)

    def resize(self, x, side):
        if _shape(x)[-2:] == (side, side):
            return x
        layer = self.network.add_resize(x)
        layer.resize_mode = trt.InterpolationMode.LINEAR
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
        layer.shape = (*_shape(x)[:-2], side, side)
        return layer.get_output(0)


def _tower(g, x, name, taps=()):
    batch = x.shape[0]
    patches = GRID_SIDE**2
    tokens = 1 + patches
    embeddings = f"{name}.embeddings"
    x = g.conv(
        x, f"{embeddings}.patch_embeddings.projection", HIDDEN, PATCH_STRIDE, stride=PATCH_STRIDE
    )
    x = g.shuffle(x, shape=(batch, HIDDEN, patches), after=(0, 2, 1))
    cls = g.constant(g.weight(f"{embeddings}.cls_token", (1, 1, HIDDEN)))
    cls = g.network.add_slice(cls, (0, 0, 0), (batch, 1, HIDDEN), (0, 1, 1)).get_output(0)
    position = g.constant(g.weight(f"{embeddings}.position_embeddings", (1, tokens, HIDDEN)))
    x = g.add(g.concat([cls, x], axis=1), position)

    scale = g.constant(np.full((1, 1, 1, 1), 1 / math.sqrt(HIDDEN // HEADS), dtype=np.float32))
    captured = {}
    for index in range(LAYERS):
        prefix = f"{name}.encoder.layer.{index}"
        normalized = g.norm(x, f"{prefix}.norm1")
        q, k, v = [
            g.shuffle(
                g.linear(normalized, f"{prefix}.attention.attention.{key}", HIDDEN),
                shape=(batch, tokens, HEADS, HIDDEN // HEADS),
                after=(0, 2, 1, 3),
            )
            for key in ("query", "key", "value")
        ]
        logits = g.mul(g.matmul(q, k, transpose=True), scale)
        softmax = g.network.add_softmax(logits)
        softmax.axes = 1 << 3
        context = g.matmul(softmax.get_output(0), v)
        context = g.shuffle(context, before=(0, 2, 1, 3), shape=(batch, tokens, HIDDEN))
        attended = g.linear(context, f"{prefix}.attention.output.dense", HIDDEN)
        alpha = g.constant(g.weight(f"{prefix}.layer_scale1.lambda1", (HIDDEN,)), (1, 1, HIDDEN))
        x = g.add(x, g.mul(attended, alpha))

        mlp = g.linear(g.norm(x, f"{prefix}.norm2"), f"{prefix}.mlp.fc1", HIDDEN * 4)
        mlp = g.linear(g.activate(mlp, trt.ActivationType.GELU_ERF), f"{prefix}.mlp.fc2", HIDDEN)
        alpha = g.constant(g.weight(f"{prefix}.layer_scale2.lambda1", (HIDDEN,)), (1, 1, HIDDEN))
        x = g.add(x, g.mul(mlp, alpha))
        if index in taps:
            captured[index] = x
    return g.norm(x, f"{name}.layernorm"), captured


# Each tuple holds the scaled image size, tile count on either axis,
# inter-tile stride, and feature cells cropped from each internal edge.
_LEVELS = ((IMAGE_SIDE, 5, 288, 3), (IMAGE_SIDE // 2, 3, 192, 6), (PATCH_SIDE, 1, 384, 0))


def _maps(g, tokens, start, boxes, padding, side):
    channels = tokens.shape[-1]
    x = g.slice(tokens, (start, 1, 0), (boxes * boxes, GRID_SIDE**2, channels))
    x = g.shuffle(x, shape=(boxes * boxes, GRID_SIDE, GRID_SIDE, channels), after=(0, 3, 1, 2))
    if boxes == 1:
        return x
    rows = []
    for y in range(boxes):
        row = []
        top = padding if y > 0 else 0
        bottom = padding if y + 1 < boxes else 0
        for col in range(boxes):
            left = padding if col > 0 else 0
            right = padding if col + 1 < boxes else 0
            row.append(
                g.slice(
                    x,
                    (y * boxes + col, 0, top, left),
                    (1, channels, GRID_SIDE - top - bottom, GRID_SIDE - left - right),
                )
            )
        rows.append(g.concat(row, axis=3))
    return g.resize(g.concat(rows, axis=2), side)


def _features(g, image):
    blocks = []
    starts = []
    for side, boxes, stride, _ in _LEVELS:
        starts.append(len(blocks))
        scaled = g.resize(image, side)
        blocks.extend(
            g.slice(scaled, (0, 0, y * stride, x * stride), (1, 3, PATCH_SIDE, PATCH_SIDE))
            for y in range(boxes)
            for x in range(boxes)
        )
    encoder = "depth_pro.encoder"
    output, taps = _tower(g, g.concat(blocks, axis=0), f"{encoder}.patch_encoder.model", TAPS)
    features = [
        _maps(g, output, start, boxes, padding, side // PATCH_STRIDE)
        for (side, boxes, _, padding), start in zip(_LEVELS, starts, strict=True)
    ][::-1]
    features.extend(_maps(g, taps[tap], 0, 5, 3, IMAGE_SIDE // PATCH_STRIDE) for tap in TAPS)
    global_tokens, _ = _tower(g, g.resize(image, PATCH_SIDE), f"{encoder}.image_encoder.model")
    return _maps(g, global_tokens, 0, 1, 0, GRID_SIDE), features


def _neck(g, image_features, patch_features):
    neck = "depth_pro.neck"
    up = f"{neck}.feature_upsample"
    global_map = g.upsample(image_features, f"{up}.image_block.layers.0", 1024, bias=True)
    maps = []
    for i, x in enumerate(patch_features):
        if i < 3:
            name = f"{up}.scaled_images.{i}.layers"
            width, upsample_count = (1024, 1024, 512)[i], 1
        else:
            name = f"{up}.intermediate.{i - 3}.layers"
            width, upsample_count = 256, i - 1
        x = g.conv(x, f"{name}.0", width, bias=False)
        for layer in range(1, upsample_count + 1):
            x = g.upsample(x, f"{name}.{layer}", width)
        maps.append(x)
    maps[0] = g.conv(
        g.concat([maps[0], global_map], axis=1), f"{neck}.fuse_image_with_low_res", 1024
    )
    return [
        g.conv(x, f"{neck}.feature_projection.projections.{i}", 256, 3, pad=1, bias=False)
        if i < 4
        else x
        for i, x in enumerate(maps)
    ]


def _residual(g, x, name):
    y = g.conv(g.activate(x), f"{name}.convolution1", 256, 3, pad=1)
    y = g.conv(g.activate(y), f"{name}.convolution2", 256, 3, pad=1)
    return g.add(x, y)


def _depth(g, features):
    x = features[0]
    for i, skip in enumerate(features):
        name = f"fusion_stage.intermediate.{i}" if i < 4 else "fusion_stage.final"
        if i > 0:
            x = g.add(x, _residual(g, skip, f"{name}.residual_layer1"))
        x = _residual(g, x, f"{name}.residual_layer2")
        if i < 4:
            x = g.upsample(x, f"{name}.deconv", 256)
        x = g.conv(x, f"{name}.projection", 256)
    x = g.conv(x, "head.layers.0", 128, 3, pad=1)
    x = g.upsample(x, "head.layers.1", 128, bias=True)
    x = g.activate(g.conv(x, "head.layers.2", 32, 3, pad=1))
    return g.activate(g.conv(x, "head.layers.4", 1))


def _field_of_view(g, image, global_features):
    name = "fov_model"
    fov, _ = _tower(g, g.resize(image, PATCH_SIDE), f"{name}.fov_encoder.model")
    fov = g.linear(fov, f"{name}.fov_encoder.neck", 128)
    fov = _maps(g, fov, 0, 1, 0, GRID_SIDE)
    global_features = g.activate(g.conv(global_features, f"{name}.conv", 128, 3, stride=2, pad=1))
    x = g.add(fov, global_features)
    x = g.activate(g.conv(x, f"{name}.head.layers.0", 64, 3, stride=2, pad=1))
    x = g.activate(g.conv(x, f"{name}.head.layers.2", 32, 3, stride=2, pad=1))
    return g.conv(x, f"{name}.head.layers.4", 1, 6)


def _build_network(network, checkpoint, precision="fp32"):
    g = _Graph(network, checkpoint, precision)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIDE, IMAGE_SIDE))
    image = g.cast(pixels, g.dtype)
    features = _neck(g, *_features(g, image))
    depth = _depth(g, features)
    fov = _field_of_view(g, image, features[0])
    for tensor, name, expected in (
        (depth, "inverse_depth", (1, 1, IMAGE_SIDE, IMAGE_SIDE)),
        (fov, "field_of_view", (1, 1, 1, 1)),
    ):
        if _shape(tensor) != expected:
            raise RuntimeError(f"DepthPro {name}: shape {_shape(tensor)} != {expected}")
        tensor = g.cast(tensor, trt.float32)
        tensor.name = name
        network.mark_output(tensor)
    unused = set(checkpoint.keys()) - g.weights.keys()
    unused = {
        name
        for name in unused
        if not name.startswith("fusion_stage.intermediate.0.residual_layer1.")
    }
    if unused:
        raise ValueError(f"Unmapped DepthPro checkpoint tensors: {sorted(unused)[:8]}")
    # Keep NumPy weight buffers alive until TensorRT finishes serializing the plan.
    return g


def build_plan(root, *, verbose, precision="fp32"):
    """Serialize the engine in ``precision`` (fp16 or fp32); inputs and outputs are float32."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    with safe_open(root / "model.safetensors", framework="numpy") as checkpoint:
        graph = _build_network(network, checkpoint, precision)
        plan = builder.build_serialized_network(graph.network, config)
    if plan is None:
        raise RuntimeError("DepthPro TensorRT engine build failed")
    return bytes(plan)
