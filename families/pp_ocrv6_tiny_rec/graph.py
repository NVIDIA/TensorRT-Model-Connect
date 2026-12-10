# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-LCNetV4 small stem, residual backbone, and CTC projection."""

import tensorrt as trt

from .model import batch_norm_affine
from .support import STAGES
from .weights import BACKBONE


def _conv(network, tensor, weights, key, *, stride=1, padding=0, groups=1, spatial=None):
    kernel = weights[key + ".weight"]
    bias = weights.get(key + ".bias")
    layer = network.add_convolution_nd(
        tensor,
        kernel.shape[0],
        spatial if spatial is not None else kernel.shape[2:],
        trt.Weights(kernel),
        trt.Weights(bias) if bias is not None else trt.Weights(),
    )
    layer.name = key
    layer.stride_nd = (stride, stride) if isinstance(stride, int) else tuple(stride)
    layer.padding_nd = (padding, padding) if isinstance(padding, int) else padding
    layer.num_groups = groups
    return layer.get_output(0)


def _activation(network, tensor, kind):
    return network.add_activation(tensor, kind).get_output(0)


def _affine(network, tensor, weights, key, constants):
    scale, shift = batch_norm_affine(
        weights[key + ".weight"],
        weights[key + ".bias"],
        weights[key + ".running_mean"],
        weights[key + ".running_var"],
    )
    constants.extend((scale, shift))
    return network.add_scale_nd(
        tensor, trt.ScaleMode.CHANNEL, trt.Weights(shift), trt.Weights(scale), trt.Weights(), 1
    ).get_output(0)


def _normalized_conv(network, tensor, weights, key, constants, **options):
    tensor = _conv(network, tensor, weights, key + ".convolution", **options)
    return _affine(network, tensor, weights, key + ".normalization", constants)


def _elementwise(network, left, right, operation):
    return network.add_elementwise(left, right, operation).get_output(0)


def _hard_sigmoid(network, tensor):
    layer = network.add_activation(tensor, trt.ActivationType.HARD_SIGMOID)
    layer.alpha = 1 / 6
    layer.beta = 0.5
    return layer.get_output(0)


def _squeeze_excitation(network, tensor, weights, key):
    pooled = network.add_reduce(tensor, trt.ReduceOperation.AVG, 0b1100, True).get_output(0)
    gate = _conv(network, pooled, weights, key + ".0")
    gate = _activation(network, gate, trt.ActivationType.RELU)
    gate = _conv(network, gate, weights, key + ".2")
    return _elementwise(
        network, tensor, _hard_sigmoid(network, gate), trt.ElementWiseOperation.PROD
    )


def build_logits(network, pixels, weights, constants):
    gelu = trt.ActivationType.GELU_ERF
    stem = BACKBONE + ".convolution"
    tensor = _normalized_conv(
        network, pixels, weights, stem + ".conv1", constants, stride=2, padding=1
    )
    tensor = _activation(network, tensor, gelu)
    tensor = _normalized_conv(
        network, tensor, weights, stem + ".conv2", constants, stride=2, padding=1
    )

    for stage, blocks in enumerate(STAGES):
        for index, (kernel, channels, output, stride, use_se) in enumerate(blocks):
            key = f"{BACKBONE}.blocks.{stage}.blocks.{index}"
            residual = stride == 1 and channels == output
            options = {"groups": channels, "padding": kernel // 2, "stride": stride}
            if residual:
                tensor = _conv(network, tensor, weights, key + ".token_conv", **options)
            else:
                tensor = _normalized_conv(
                    network, tensor, weights, key + ".token_conv", constants, **options
                )
            if use_se:
                tensor = _squeeze_excitation(
                    network, tensor, weights, key + ".token_squeeze_excitation.convolutions"
                )
            token = tensor
            tensor = _normalized_conv(network, tensor, weights, key + ".channel_conv1", constants)
            tensor = _activation(network, tensor, gelu)
            tensor = _normalized_conv(network, tensor, weights, key + ".channel_conv2", constants)
            if residual:
                tensor = _elementwise(network, token, tensor, trt.ElementWiseOperation.SUM)

    pool = network.add_pooling_nd(tensor, trt.PoolingType.AVERAGE, (3, 2))
    pool.stride_nd = (3, 2)
    tensor = pool.get_output(0)
    for index, size, groups in ((1, 5, 160), (2, 1, 1)):
        tensor = _conv(
            network,
            tensor,
            weights,
            f"head.conv{index}",
            groups=groups,
            padding=(0, size // 2),
            spatial=(1, size),
        )
        tensor = _affine(network, tensor, weights, f"head.norm{index}", constants)
        tensor = _elementwise(
            network, tensor, _hard_sigmoid(network, tensor), trt.ElementWiseOperation.PROD
        )
    tensor = _conv(network, tensor, weights, "head.fc1", spatial=(1, 1))
    # CTC needs only row-wise argmax. Softmax does not change its index.
    return _conv(network, tensor, weights, "head.fc2", spatial=(1, 1))
