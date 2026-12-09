# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-LCNetV4 and the residual squeeze-and-excitation pyramid for PP-OCRv6 Tiny detection."""

import tensorrt as trt

from .support import BACKBONE
from .weights import fold_batch_norm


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
        trt.Weights(bias) if bias is not None else trt.Weights(),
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
    scale, shift = fold_batch_norm(
        weights[norm + ".weight"],
        weights[norm + ".bias"],
        weights[norm + ".running_mean"],
        weights[norm + ".running_var"],
    )
    constants.extend((scale, shift))
    layer = network.add_scale_nd(
        x, trt.ScaleMode.CHANNEL, trt.Weights(shift), trt.Weights(scale), trt.Weights(), 1
    )
    x = layer.get_output(0)
    return _activation(network, x, trt.ActivationType.RELU) if relu else x


def _concat(network, values):
    layer = network.add_concatenation(values)
    layer.axis = 1
    return layer.get_output(0)


def _stem(network, x, weights, constants):
    prefix = "model.backbone.encoder.convolution."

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


def _squeeze_excitation(network, x, weights, prefix):
    gate = network.add_reduce(x, trt.ReduceOperation.AVG, 0b1100, True).get_output(0)
    gate = _conv(network, gate, weights, prefix + ".convolutions.0")
    gate = _activation(network, gate, trt.ActivationType.RELU)
    gate = _conv(network, gate, weights, prefix + ".convolutions.2")
    hard_sigmoid = network.add_activation(gate, trt.ActivationType.HARD_SIGMOID)
    hard_sigmoid.alpha = 1.0 / 6.0
    hard_sigmoid.beta = 0.5
    return _combine(network, x, hard_sigmoid.get_output(0), trt.ElementWiseOperation.PROD)


def _backbone(network, x, weights, constants):
    x = _stem(network, x, weights, constants)
    features = []
    for stage, blocks in enumerate(BACKBONE["block_configs"]):
        for index, (kernel, channels, out_channels, stride, use_se) in enumerate(blocks):
            prefix = f"model.backbone.encoder.blocks.{stage}.blocks.{index}"
            residual = channels == out_channels and stride == 1
            token_key = prefix + ".token_conv"
            if residual:
                x = _conv(network, x, weights, token_key, groups=channels, padding=kernel // 2)
            else:
                x = _normalized_conv(
                    network,
                    x,
                    weights,
                    token_key,
                    constants,
                    groups=channels,
                    stride=stride,
                    padding=kernel // 2,
                )
            if use_se:
                x = _squeeze_excitation(network, x, weights, prefix + ".token_squeeze_excitation")
            token = x
            x = _normalized_conv(network, x, weights, prefix + ".channel_conv1", constants)
            x = _activation(network, x, trt.ActivationType.GELU_ERF)
            x = _normalized_conv(network, x, weights, prefix + ".channel_conv2", constants)
            if residual:
                x = _combine(network, token, x)
        features.append(x)
    return features


def _expand(network, x, factor):
    layer = network.add_resize(x)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.scales = (1.0, 1.0, float(factor), float(factor))
    return layer.get_output(0)


def _neck_squeeze_excitation(network, x, weights, prefix):
    gate = network.add_reduce(x, trt.ReduceOperation.AVG, 0b1100, True).get_output(0)
    gate = _conv(network, gate, weights, prefix + ".conv1")
    gate = _activation(network, gate, trt.ActivationType.RELU)
    gate = _conv(network, gate, weights, prefix + ".conv2")
    hard_sigmoid = network.add_activation(gate, trt.ActivationType.HARD_SIGMOID)
    hard_sigmoid.alpha = 0.2
    hard_sigmoid.beta = 0.5
    return _combine(network, x, hard_sigmoid.get_output(0), trt.ElementWiseOperation.PROD)


def _fuse(network, features, weights):
    neck = "model.neck"
    pyramid = []
    for i, feature in enumerate(features):
        prefix = f"{neck}.insert_conv.{i}"
        x = _conv(network, feature, weights, prefix + ".in_conv")
        gate = _neck_squeeze_excitation(network, x, weights, prefix + ".squeeze_excitation_block")
        pyramid.append(_combine(network, x, gate))

    for i in range(2, -1, -1):
        pyramid[i] = _combine(network, pyramid[i], _expand(network, pyramid[i + 1], 2))

    fused = []
    for i, feature in enumerate(pyramid):
        prefix = f"{neck}.input_conv.{i}"
        x = _conv(
            network, feature, weights, prefix + ".depthwise_convolution", groups=64, padding=2
        )
        x = _conv(network, x, weights, prefix + ".pointwise_convolution")
        gate = _neck_squeeze_excitation(network, x, weights, prefix + ".squeeze_excitation_module")
        x = _combine(network, x, gate)
        fused.append(_expand(network, x, 2**i) if i else x)
    return _concat(network, fused[::-1])


def build_probability_map(network, pixels, weights, constants):
    stages = _backbone(network, pixels, weights, constants)
    x = _fuse(network, stages, weights)
    x = _normalized_conv(
        network, x, weights, "head.conv_down", constants, norm_name="norm", padding=1, relu=True
    )
    x = _normalized_conv(
        network,
        x,
        weights,
        "head.conv_up",
        constants,
        norm_name="norm",
        stride=2,
        transpose=True,
        relu=True,
    )
    x = _conv(network, x, weights, "head.conv_final", stride=2, transpose=True)
    return _activation(network, x, trt.ActivationType.SIGMOID)
