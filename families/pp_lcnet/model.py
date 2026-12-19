# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the PP-LCNet document orientation graph in TensorRT FP32."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import IMAGE_SIZE, Checkpoint, validate_checkpoint
from .support import LABELS, STAGES

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_lcnet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pp_lcnet does not support max_prefill_tokens")
    if (
        request.task != "image_to_class_scores"
        or request.precision != "fp32"
        or request.backend != "trt"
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
        raise ValueError("PP-LCNet requires a single-image FP32 TensorRT build")
    model_dir = Path(request.model_dir)
    validate_checkpoint(model_dir)
    plan = _build_engine(Checkpoint(model_dir / "model.safetensors"), request.verbose)
    writer.set_header(family="pp_lcnet", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)


def _output(layer):
    if layer is None:
        raise RuntimeError("TensorRT rejected a PP-LCNet layer")
    return layer.get_output(0)


def _build_engine(weights, verbose):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    layer_weights: list[np.ndarray] = []
    _add_classifier(network, weights, trt, layer_weights)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the PP-LCNet classifier")
    return bytes(plan)


def _add_classifier(network, weights, trt, layer_weights):
    prod = trt.ElementWiseOperation.PROD

    def convolution(value, kernel, bias, *, stride=1, groups=1):
        # TensorRT may read the arrays when it builds the engine.
        layer_weights.append(kernel)
        if bias is not None:
            layer_weights.append(bias)
        layer = network.add_convolution_nd(
            value,
            kernel.shape[0],
            kernel.shape[2:],
            kernel,
            trt.Weights() if bias is None else bias,
        )
        result = _output(layer)
        layer.stride_nd = (stride,) * 2
        layer.padding_nd = (kernel.shape[2] // 2,) * 2
        layer.num_groups = groups
        return result

    def activation(value, kind):
        return _output(network.add_activation(value, kind))

    def hard_sigmoid(value):
        layer = network.add_activation(value, trt.ActivationType.HARD_SIGMOID)
        result = _output(layer)
        layer.alpha = 1.0 / 6.0
        layer.beta = 0.5
        return result

    def hard_swish(value):
        return _output(network.add_elementwise(value, hard_sigmoid(value), prod))

    def global_mean(value):
        return _output(
            network.add_reduce(value, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), True)
        )

    def normalized(value, prefix, shape, *, stride=1, groups=1):
        kernel, bias = weights.normalized_convolution(prefix, shape)
        return hard_swish(convolution(value, kernel, bias, stride=stride, groups=groups))

    def squeeze_excitation(value, prefix, channels):
        hidden = global_mean(value)
        for index, input_width, output_width in (
            (0, channels, channels // 4),
            (2, channels // 4, channels),
        ):
            name = f"{prefix}.convolutions.{index}"
            kernel = weights.tensor(f"{name}.weight", (output_width, input_width, 1, 1))
            bias = weights.tensor(f"{name}.bias", (output_width,))
            hidden = convolution(hidden, kernel, bias)
            hidden = (
                activation(hidden, trt.ActivationType.RELU) if index == 0 else hard_sigmoid(hidden)
            )
        return _output(network.add_elementwise(value, hidden, prod))

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the PP-LCNet input")
    hidden = normalized(pixels, "encoder.convolution", (16, 3, 3, 3), stride=2)
    for stage, blocks in enumerate(STAGES):
        for block, (size, input_width, output_width, stride, use_se) in enumerate(blocks):
            prefix = f"encoder.blocks.{stage}.layers.{block}"
            hidden = normalized(
                hidden,
                f"{prefix}.depthwise_convolution",
                (input_width, 1, size, size),
                stride=stride,
                groups=input_width,
            )
            if use_se:
                hidden = squeeze_excitation(
                    hidden, f"{prefix}.squeeze_excitation_module", input_width
                )
            hidden = normalized(
                hidden, f"{prefix}.pointwise_convolution", (output_width, input_width, 1, 1)
            )

    kernel = weights.tensor("last_convolution.weight", (1280, 512, 1, 1))
    hidden = hard_swish(convolution(global_mean(hidden), kernel, None))
    # The published reference applies the checkpoint's inference dropout scale.
    dropout_scale = np.full((1, 1, 1, 1), 0.8, np.float32)
    layer_weights.append(dropout_scale)
    scale = _output(network.add_constant(dropout_scale.shape, dropout_scale))
    hidden = _output(network.add_elementwise(hidden, scale, prod))
    classes = len(LABELS)
    kernel = weights.tensor("head.weight", (classes, 1280)).reshape(classes, 1280, 1, 1)
    scores = convolution(hidden, kernel, weights.tensor("head.bias", (classes,)))
    reshape = network.add_shuffle(scores)
    logits = _output(reshape)
    reshape.reshape_dims = (1, classes)
    if tuple(logits.shape) != (1, classes) or logits.dtype != trt.float32:
        raise RuntimeError("Unexpected PP-LCNet classification output")
    logits.name = "logits"
    network.mark_output(logits)
