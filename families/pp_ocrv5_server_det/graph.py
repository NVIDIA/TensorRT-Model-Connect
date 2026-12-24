# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HGNetV2 and path aggregation for PP-OCRv5 server detection."""

import numpy as np
import tensorrt as trt

from .support import HGNET_STAGES


def _numpy_type(tensor):
    return np.float16 if tensor.dtype == trt.float16 else np.float32


def _conv(network, x, weights, key, *, stride=1, padding=0, groups=1, transpose=False):
    kernel = weights[key + ".weight"]
    bias = weights.get(key + ".bias")
    output_channels = kernel.shape[1 if transpose else 0]
    add = network.add_deconvolution_nd if transpose else network.add_convolution_nd
    layer = add(
        x,
        output_channels,
        kernel.shape[2:],
        trt.Weights(kernel),
        trt.Weights(bias) if bias is not None else trt.Weights(x.dtype),
    )
    layer.name = key
    layer.stride_nd = (stride, stride)
    layer.padding_nd = (padding, padding) if isinstance(padding, int) else padding
    layer.num_groups = groups
    return layer.get_output(0)


def _combine(network, lhs, rhs, op=trt.ElementWiseOperation.SUM):
    return network.add_elementwise(lhs, rhs, op).get_output(0)


def _activation(network, x, kind):
    return network.add_activation(x, kind).get_output(0)


def _normalized_conv(
    network, x, weights, key, constants, *, norm_name="normalization", relu=False, **kwargs
):
    x = _conv(network, x, weights, key + ".convolution", **kwargs)
    norm = key + "." + norm_name
    scale = weights[norm + ".weight"] / np.sqrt(weights[norm + ".running_var"] + 1e-5)
    shift = weights[norm + ".bias"] - weights[norm + ".running_mean"] * scale
    scale, shift = scale.astype(_numpy_type(x)), shift.astype(_numpy_type(x))
    constants.extend((scale, shift))
    layer = network.add_scale_nd(
        x, trt.ScaleMode.CHANNEL, trt.Weights(shift), trt.Weights(scale), trt.Weights(x.dtype), 1
    )
    x = layer.get_output(0)
    return _activation(network, x, trt.ActivationType.RELU) if relu else x


def _concat(network, values):
    layer = network.add_concatenation(values)
    layer.axis = 1
    return layer.get_output(0)


def _stem(network, x, weights, constants):
    prefix = "model.backbone.embedder."

    def stem_conv(value, part, stride=1, padding=0):
        return _normalized_conv(
            network,
            value,
            weights,
            prefix + part,
            constants,
            stride=stride,
            padding=padding,
            relu=True,
        )

    x = stem_conv(x, "stem1", stride=2, padding=1)
    x = network.add_padding_nd(x, (0, 0), (1, 1)).get_output(0)
    branch = stem_conv(x, "stem2a")
    branch = network.add_padding_nd(branch, (0, 0), (1, 1)).get_output(0)
    branch = stem_conv(branch, "stem2b")
    pool = network.add_pooling_nd(x, trt.PoolingType.MAX, (2, 2))
    pool.stride_nd = (1, 1)
    x = _concat(network, [pool.get_output(0), branch])
    x = stem_conv(x, "stem3", stride=2, padding=1)
    return stem_conv(x, "stem4")


def _dense_block(network, x, weights, prefix, middle, kernel, light, constants):
    outputs = [x]
    for index in range(6):
        key = f"{prefix}.layers.{index}"
        if light:
            x = _normalized_conv(network, x, weights, key + ".conv1", constants)
            key += ".conv2"
        x = _normalized_conv(
            network,
            x,
            weights,
            key,
            constants,
            padding=kernel // 2,
            groups=middle if light else 1,
            relu=True,
        )
        outputs.append(x)
    y = _concat(network, outputs)
    for index in range(2):
        y = _normalized_conv(
            network, y, weights, f"{prefix}.aggregation.{index}", constants, relu=True
        )
    return y


def _backbone(network, x, weights, constants):
    x = _stem(network, x, weights, constants)
    features = []
    for index, (channels, middle, _, depth, kernel) in enumerate(HGNET_STAGES):
        stage = f"model.backbone.encoder.stages.{index}"
        if index:
            x = _normalized_conv(
                network,
                x,
                weights,
                stage + ".downsample",
                constants,
                groups=channels,
                stride=2,
                padding=1,
            )
        for block in range(depth):
            y = _dense_block(
                network,
                x,
                weights,
                f"{stage}.blocks.{block}",
                middle,
                kernel,
                index >= 2,
                constants,
            )
            x = _combine(network, x, y) if block else y
        features.append(x)
    return features


def _expand(network, x, factor):
    layer = network.add_resize(x)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.scales = (1.0, 1.0, float(factor), float(factor))
    return layer.get_output(0)


def _intraclass(network, x, weights, key, constants):
    y = _conv(network, x, weights, key + ".conv_reduce_channel")
    for ratio, padding in (("long", 3), ("mid", 2), ("short", 1)):
        square = _conv(
            network, y, weights, f"{key}.symmetric_conv_long_{ratio}ratio", padding=padding
        )
        vertical = _conv(
            network,
            y,
            weights,
            f"{key}.vertical_long_to_small_conv_{ratio}ratio",
            padding=(padding, 0),
        )
        horizontal = _conv(
            network,
            y,
            weights,
            f"{key}.horizontal_small_to_long_conv_{ratio}ratio",
            padding=(0, padding),
        )
        y = _combine(network, _combine(network, square, vertical), horizontal)
    y = _normalized_conv(
        network, y, weights, key + ".conv_final", constants, norm_name="norm", relu=True
    )
    return _combine(network, x, y)


def _fuse(network, features, weights, constants):
    neck = "model.neck"
    top_down = [
        _conv(network, x, weights, f"{neck}.input_channel_adjustment_convolution.{i}")
        for i, x in enumerate(features)
    ]
    for i in range(2, -1, -1):
        top_down[i] = _combine(network, top_down[i], _expand(network, top_down[i + 1], 2))
    bottom_up = [
        _conv(network, x, weights, f"{neck}.input_feature_projection_convolution.{i}", padding=4)
        for i, x in enumerate(top_down)
    ]
    for i in range(1, 4):
        down = _conv(
            network,
            bottom_up[i - 1],
            weights,
            f"{neck}.path_aggregation_head_convolution.{i - 1}",
            stride=2,
            padding=1,
        )
        bottom_up[i] = _combine(network, bottom_up[i], down)
    fused = []
    for i, x in enumerate(bottom_up):
        x = _conv(
            network, x, weights, f"{neck}.path_aggregation_lateral_convolution.{i}", padding=4
        )
        x = _intraclass(network, x, weights, f"{neck}.intraclass_blocks.{i}", constants)
        fused.append(_expand(network, x, 2**i) if i else x)
    return _concat(network, fused[::-1])


def build_probability_map(network, pixels, weights, constants):
    stages = _backbone(network, pixels, weights, constants)
    x = _fuse(network, stages, weights, constants)
    binarize = "head.binarize_head"
    x = _normalized_conv(
        network,
        x,
        weights,
        binarize + ".conv_down",
        constants,
        norm_name="norm",
        padding=1,
        relu=True,
    )
    features = _normalized_conv(
        network,
        x,
        weights,
        binarize + ".conv_up",
        constants,
        norm_name="norm",
        stride=2,
        transpose=True,
        relu=True,
    )
    logits = _conv(network, features, weights, binarize + ".conv_final", stride=2, transpose=True)
    initial = _activation(network, logits, trt.ActivationType.SIGMOID)
    local = "head.local_refinement_module"
    x = _concat(network, [initial, _expand(network, features, 2)])
    x = _normalized_conv(
        network,
        x,
        weights,
        local + ".convolution_backbone",
        constants,
        norm_name="norm",
        padding=1,
        relu=True,
    )
    x = _conv(network, x, weights, local + ".convolution_final")
    refined = _activation(network, x, trt.ActivationType.SIGMOID)
    summed = _combine(network, initial, refined)
    half = np.full((1, 1, 1, 1), 0.5, dtype=_numpy_type(summed))
    constants.append(half)
    scale = network.add_constant(half.shape, trt.Weights(half)).get_output(0)
    return _combine(network, summed, scale, trt.ElementWiseOperation.PROD)
