# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the FP32 ConvNeXt V2 classifier as a strongly typed TensorRT network."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import CLASSES, DEPTHS, IMAGE_SIZE, STEM, WIDTHS, load_weights, read_metadata

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("convnextv2 does not support dynamic_kv_cache")
    if request.task != "image_to_class_scores" or request.precision.lower() != "fp32":
        raise ValueError("ConvNeXt V2 requires image_to_class_scores at FP32 precision")

    if (
        request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.image_height not in (None, IMAGE_SIZE)
        or request.image_width not in (None, IMAGE_SIZE)
    ):
        raise ValueError("Unsupported ConvNeXt V2 build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("convnextv2 does not support max_prefill_tokens")

    metadata = read_metadata(request.model_dir)
    weights = load_weights(request.model_dir)
    plan = _build_engine(weights, request.verbose)
    writer.set_header(family="convnextv2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", metadata)


def _build_engine(weights, verbose):
    import tensorrt as trt

    from . import graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 11 networks are strongly typed by default.
    network = builder.create_network()
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)

    def parameters(prefix):
        return weights[f"{prefix}.weight"], weights[f"{prefix}.bias"]

    def convolution(value, prefix, *, stride=1, padding=0, groups=1):
        kernel, bias = parameters(prefix)
        # A linear layer over channels is exactly a 1x1 convolution on NCHW.
        if kernel.ndim == 2:
            kernel = kernel[:, :, None, None]
        layer = network.add_convolution_nd(
            value, kernel.shape[0], kernel.shape[2:], np.ascontiguousarray(kernel), bias
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected convolution {prefix}")
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return graph.output(layer)

    def layer_norm(value, prefix, epsilon=1e-6):
        gain, bias = parameters(prefix)
        layer = network.add_normalization_v2(
            value,
            graph.constant(network, gain.reshape(1, -1, 1, 1)),
            graph.constant(network, bias.reshape(1, -1, 1, 1)),
            1 << 1,
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected LayerNorm {prefix}")
        layer.epsilon = epsilon
        return graph.output(layer)

    mul = trt.ElementWiseOperation.PROD
    add = trt.ElementWiseOperation.SUM

    def gelu(value):
        scaled = graph.elementwise(network, value, graph.scalar(network, 2**-0.5), mul)
        erf = graph.output(network.add_unary(scaled, trt.UnaryOperation.ERF))
        gate = graph.elementwise(network, erf, graph.scalar(network, 1), add)
        half = graph.elementwise(network, value, graph.scalar(network, 0.5), mul)
        return graph.elementwise(network, half, gate, mul)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the ConvNeXt V2 input")
    hidden = convolution(pixels, f"{STEM}.patch_embeddings", stride=4)
    hidden = layer_norm(hidden, f"{STEM}.layernorm")
    for stage, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
        prefix = f"convnextv2.encoder.stages.{stage}"
        if stage:
            hidden = layer_norm(hidden, f"{prefix}.downsampling_layer.0")
            hidden = convolution(hidden, f"{prefix}.downsampling_layer.1", stride=2)
        for index in range(depth):
            block = f"{prefix}.layers.{index}"
            shortcut = hidden
            hidden = convolution(hidden, f"{block}.dwconv", padding=3, groups=width)
            hidden = layer_norm(hidden, f"{block}.layernorm")
            hidden = gelu(convolution(hidden, f"{block}.pwconv1"))
            hidden = graph.global_response_norm(network, hidden, *parameters(f"{block}.grn"))
            hidden = convolution(hidden, f"{block}.pwconv2")
            hidden = graph.elementwise(network, shortcut, hidden, add)

    hidden = graph.reduce(network, hidden, trt.ReduceOperation.AVG, graph.SPATIAL_AXES)
    hidden = layer_norm(hidden, "convnextv2.layernorm", epsilon=1e-12)
    classifier = convolution(hidden, "classifier")
    reshape = network.add_shuffle(classifier)
    if reshape is None:
        raise RuntimeError("TensorRT rejected the ConvNeXt V2 output reshape")
    reshape.reshape_dims = (1, CLASSES)
    logits = graph.output(reshape)
    if tuple(logits.shape) != (1, CLASSES):
        raise RuntimeError("Unexpected ConvNeXt V2 output shape")
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the ConvNeXt V2 classifier")
    return bytes(plan)
