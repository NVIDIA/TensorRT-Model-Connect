# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TensorRT build for the preactivation BiT-50 image classifier."""

from pathlib import Path

import numpy as np

from . import checkpoint as ckpt
from .support import TASK

_WEIGHT_EPS = 1e-8
_NORM_EPS = 1e-5


def _output(layer, name):
    if layer is None:
        raise RuntimeError(f"TensorRT rejected the BiT-50 operation {name}")
    layer.name = name
    return layer.get_output(0)


def _reshape(network, x, shape, name):
    layer = network.add_shuffle(x)
    value = _output(layer, name)
    layer.reshape_dims = shape
    return value


def _constant(trt, network, weights, values, name):
    return _output(network.add_constant(values.shape, trt.Weights(weights.retain(values))), name)


def _convolution(trt, network, x, weights, name, out_channels, size, stride=1):
    shape = (out_channels, x.shape[1], size, size)
    kernel = ckpt.standardize(weights.take(f"{name}.weight", shape), _WEIGHT_EPS)
    layer = network.add_convolution_nd(
        x, out_channels, (size, size), trt.Weights(weights.retain(kernel)), trt.Weights()
    )
    value = _output(layer, name)
    layer.stride_nd = (stride, stride)
    layer.padding_nd = (size // 2,) * 2
    return value


def _norm_relu(trt, network, x, weights, name):
    batch, channels, height, width = tuple(x.shape)
    grouped = _reshape(
        network,
        x,
        (batch, ckpt.GROUPS, channels // ckpt.GROUPS, height, width),
        name + ".group",
    )
    unit = (1, ckpt.GROUPS, 1, 1, 1)
    ones = _constant(trt, network, weights, np.ones(unit, dtype=np.float32), name + ".ones")
    zeros = _constant(trt, network, weights, np.zeros(unit, dtype=np.float32), name + ".zeros")
    axes = (1 << 2) | (1 << 3) | (1 << 4)
    layer = network.add_normalization(grouped, ones, zeros, axes)
    normalized = _output(layer, name + ".stats")
    layer.epsilon = _NORM_EPS
    restored = _reshape(network, normalized, tuple(x.shape), name + ".ungroup")
    affine = (1, channels, 1, 1)
    scale = _constant(
        trt,
        network,
        weights,
        weights.take(name + ".weight", (channels,)).reshape(affine),
        name + ".scale",
    )
    bias = _constant(
        trt,
        network,
        weights,
        weights.take(name + ".bias", (channels,)).reshape(affine),
        name + ".bias",
    )
    scaled = _output(
        network.add_elementwise(restored, scale, trt.ElementWiseOperation.PROD),
        name + ".mul",
    )
    shifted = _output(
        network.add_elementwise(scaled, bias, trt.ElementWiseOperation.SUM),
        name + ".add",
    )
    return _output(network.add_activation(shifted, trt.ActivationType.RELU), name + ".relu")


def _stem(trt, network, pixels, weights):
    x = _convolution(
        trt, network, pixels, weights, "bit.embedder.convolution", ckpt.STEM_WIDTH, 7, 2
    )
    # The reference pads with literal zero before max pooling. Pool padding
    # alone would ignore these zeros and could leave negative border maxima.
    n, c, h, w = tuple(x.shape)
    pad = network.add_slice(x, (0, 0, -1, -1), (n, c, h + 2, w + 2), (1, 1, 1, 1))
    padded = _output(pad, "stem.zero_pad")
    pad.mode = trt.SampleMode.FILL
    zero = _constant(trt, network, weights, np.array(0, dtype=np.float32), "stem.zero")
    pad.set_input(4, zero)
    pool = network.add_pooling_nd(padded, trt.PoolingType.MAX, (3, 3))
    value = _output(pool, "stem.pool")
    pool.stride_nd = (2, 2)
    return value


def _block(trt, network, x, weights, prefix, width, stride, project):
    activated = _norm_relu(trt, network, x, weights, prefix + ".norm1")
    shortcut = x
    if project:
        shortcut = _convolution(
            trt, network, activated, weights, prefix + ".downsample.conv", width, 1, stride
        )
    branch = _convolution(trt, network, activated, weights, prefix + ".conv1", width // 4, 1)
    branch = _norm_relu(trt, network, branch, weights, prefix + ".norm2")
    branch = _convolution(trt, network, branch, weights, prefix + ".conv2", width // 4, 3, stride)
    branch = _norm_relu(trt, network, branch, weights, prefix + ".norm3")
    branch = _convolution(trt, network, branch, weights, prefix + ".conv3", width, 1)
    return _output(
        network.add_elementwise(branch, shortcut, trt.ElementWiseOperation.SUM),
        prefix + ".residual",
    )


def _populate(trt, network, weights):
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, ckpt.SIDE, ckpt.SIDE))
    x = _stem(trt, network, pixels, weights)
    for stage, (width, depth) in enumerate(zip(ckpt.STAGE_WIDTHS, ckpt.STAGE_DEPTHS)):
        for block in range(depth):
            prefix = f"bit.encoder.stages.{stage}.layers.{block}"
            stride = 2 if stage > 0 and block == 0 else 1
            x = _block(trt, network, x, weights, prefix, width, stride, project=block == 0)
    x = _norm_relu(trt, network, x, weights, "bit.norm")
    pooled = _output(
        network.add_reduce(x, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), False),
        "avg_pool",
    )
    weights_tensor = _constant(
        trt,
        network,
        weights,
        weights.take("classifier.1.weight", (ckpt.CLASSES, ckpt.STAGE_WIDTHS[-1])),
        "classifier.weight",
    )
    bias = weights.take("classifier.1.bias", (ckpt.CLASSES,)).reshape(1, ckpt.CLASSES)
    bias_tensor = _constant(trt, network, weights, bias, "classifier.bias")
    product = _output(
        network.add_matrix_multiply(
            pooled,
            trt.MatrixOperation.NONE,
            weights_tensor,
            trt.MatrixOperation.TRANSPOSE,
        ),
        "classifier.matmul",
    )
    logits = _output(
        network.add_elementwise(product, bias_tensor, trt.ElementWiseOperation.SUM),
        "classifier.add",
    )
    weights.finish()
    if tuple(logits.shape) != (1, ckpt.CLASSES) or logits.dtype != trt.float32:
        raise RuntimeError("BiT-50 graph must produce one FP32 logit per class")
    logits.name = "logits"
    network.mark_output(logits)


def _engine(weights, verbose: bool) -> bytes:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    _populate(trt, network, weights)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("BiT-50 TensorRT engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build a batch-one, FP32 image classification bundle."""
    if request.family != "bit" or request.task != TASK or request.backend != "trt":
        raise ValueError(
            "BiT-50 requires the bit family, image_to_class_scores Task, and trt backend"
        )
    if (
        request.precision != "fp32"
        or request.quantization not in (None, "none")
        or request.fp32_layers
    ):
        raise ValueError("BiT-50 requires FP32 without quantization or layer overrides")
    if (
        request.max_batch_size,
        request.tensor_parallel_size,
        request.context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("BiT-50 requires batch-one, single-GPU execution")
    if request.image_height not in (None, ckpt.SIDE) or request.image_width not in (
        None,
        ckpt.SIDE,
    ):
        raise ValueError(f"BiT-50 requires a {ckpt.SIDE} by {ckpt.SIDE} engine input")
    if request.dynamic_kv_cache:
        raise NotImplementedError("bit does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("bit does not support max_prefill_tokens")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise ValueError("BiT-50 does not accept video or MTP options")
    if request.max_sequence_length not in (None, 1) or request.graph_transform is not None:
        raise ValueError("BiT-50 does not accept sequence or graph overrides")

    model_dir = Path(request.model_dir)
    labels = ckpt.read_labels(model_dir)
    plan = _engine(ckpt.open_checkpoint(model_dir), request.verbose)
    writer.set_header(family="bit", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", {"labels": labels})
    writer.add_bytes("model.plan", plan)
