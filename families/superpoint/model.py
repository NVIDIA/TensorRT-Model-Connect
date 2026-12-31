# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape SuperPoint heatmap and dense descriptor graphs (fp16 or FP32)."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

TASK = "image_to_spatial_features"
NAMES = ("score_map", "descriptors")
PRECISIONS = ("fp16", "fp32")


def build_engine(weights, height, width, precision):
    """Build the dense engine; fp16 runs the convolutions in fp16 with FP32 I/O."""
    dtype = {"fp16": trt.float16, "fp32": trt.float32}[precision]
    weight_dtype = {"fp16": np.float16, "fp32": np.float32}[precision]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    retained = []

    def conv(x, name, relu=False):
        weight = np.ascontiguousarray(weights[name + ".weight"], dtype=weight_dtype)
        bias = np.ascontiguousarray(weights[name + ".bias"], dtype=weight_dtype)
        retained.extend((weight, bias))
        layer = net.add_convolution_nd(
            x, weight.shape[0], weight.shape[2:], trt.Weights(weight), trt.Weights(bias)
        )
        layer.padding_nd = tuple(size // 2 for size in weight.shape[2:])
        y = layer.get_output(0)
        return net.add_activation(y, trt.ActivationType.RELU).get_output(0) if relu else y

    def cast(tensor, target):
        return tensor if tensor.dtype == target else net.add_cast(tensor, target).get_output(0)

    x = cast(net.add_input("pixel_values", trt.float32, (1, 1, height, width)), dtype)
    for i in range(4):
        prefix = f"encoder.conv_blocks.{i}"
        x = conv(x, prefix + ".conv_a", True)
        x = conv(x, prefix + ".conv_b", True)
        if i < 3:
            pool = net.add_pooling_nd(x, trt.PoolingType.MAX, (2, 2))
            pool.stride_nd = (2, 2)
            x = pool.get_output(0)

    # The 65-way softmax and the descriptor normalization run in FP32.
    detector = cast(
        conv(conv(x, "keypoint_decoder.conv_score_a", True), "keypoint_decoder.conv_score_b"),
        trt.float32,
    )
    probabilities = net.add_softmax(detector)
    probabilities.axes = 1 << 1
    rows, cols = height // 8, width // 8
    scores = net.add_slice(
        probabilities.get_output(0), (0, 0, 0, 0), (1, 64, rows, cols), (1, 1, 1, 1)
    )
    spatial = net.add_shuffle(scores.get_output(0))
    spatial.reshape_dims = (1, 8, 8, rows, cols)
    spatial.second_transpose = (0, 3, 1, 4, 2)
    image = net.add_shuffle(spatial.get_output(0))
    image.reshape_dims = (1, 1, height, width)

    descriptors = cast(
        conv(
            conv(x, "descriptor_decoder.conv_descriptor_a", True),
            "descriptor_decoder.conv_descriptor_b",
        ),
        trt.float32,
    )
    squared = net.add_elementwise(
        descriptors, descriptors, trt.ElementWiseOperation.PROD
    ).get_output(0)
    squared_norm = net.add_reduce(squared, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    norm = net.add_unary(squared_norm, trt.UnaryOperation.SQRT).get_output(0)
    epsilon = np.full((1, 1, 1, 1), 1e-12, dtype=np.float32)
    retained.append(epsilon)
    minimum = net.add_constant(epsilon.shape, trt.Weights(epsilon)).get_output(0)
    denominator = net.add_elementwise(norm, minimum, trt.ElementWiseOperation.MAX).get_output(0)
    unit_descriptors = net.add_elementwise(
        descriptors, denominator, trt.ElementWiseOperation.DIV
    ).get_output(0)
    for name, output in zip(NAMES, (image.get_output(0), unit_descriptors)):
        output.name = name
        net.mark_output(output)
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("SuperPoint TensorRT engine build failed")
    return bytes(plan)


def build(request, writer):
    from safetensors.numpy import load_file

    if request.task != TASK or request.backend != "trt" or request.precision not in PRECISIONS:
        raise ValueError("SuperPoint requires the fp16 or FP32 TensorRT spatial-feature task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("superpoint does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("superpoint does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("SuperPoint expects one image on one GPU without quantization")
    if (
        request.fp32_layers
        or request.max_sequence_length is not None
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.verbose
    ):
        raise ValueError("SuperPoint does not support layer, sequence, video, or verbosity overrides")
    root = Path(request.model_dir)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if (
        cfg["model_type"],
        cfg["encoder_hidden_sizes"],
        cfg["keypoint_decoder_dim"],
        cfg["descriptor_decoder_dim"],
    ) != ("superpoint", [64, 64, 128, 128], 65, 256):
        raise ValueError("unsupported SuperPoint checkpoint topology")
    height, width = (processor["size"][axis] for axis in ("height", "width"))
    if (height, width) != (480, 640):
        raise ValueError("SuperPoint currently expects 480 by 640 preprocessed images")
    if request.image_height not in (None, height) or request.image_width not in (None, width):
        raise ValueError("SuperPoint image size overrides must match the 480 by 640 checkpoint")
    writer.set_header(family="superpoint", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(load_file(str(root / "model.safetensors")), height, width, request.precision),
    )
