# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 UnivNet graph with frame-batched location-variable convolution."""

from pathlib import Path

import numpy as np

from .checkpoint import (
    DILATIONS,
    HIDDEN_CHANNELS,
    MEL_BINS,
    NOISE_CHANNELS,
    SLOPE,
    STRIDES,
    load_weights,
    validate_frames,
)


class _Graph:
    def __init__(self, trt, network, weights):
        self.trt = trt
        self.network = network
        self.weights = weights
        self.constants = []

    def constant(self, value):
        self.constants.append(value)
        return self.network.add_constant(value.shape, value).get_output(0)

    def slice(self, value, start, shape):
        return self.network.add_slice(value, start, shape, (1,) * len(shape)).get_output(0)

    def shuffle(self, value, shape, *, before=None, after=None):
        layer = self.network.add_shuffle(value)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def concat(self, values, axis):
        layer = self.network.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def binary(self, first, second, kind):
        return self.network.add_elementwise(first, second, kind).get_output(0)

    def activate(self, x, kind):
        layer = self.network.add_activation(x, kind)
        if kind == self.trt.ActivationType.LEAKY_RELU:
            layer.alpha = SLOPE
        return layer.get_output(0)

    def conv(self, x, name, *, dilation=1, stride=1, reflect=False):
        weight = self.weights[f"{name}.weight"]
        bias = self.weights[f"{name}.bias"]
        width = weight.shape[2]
        weight = weight.reshape(weight.shape[0], weight.shape[1], 1, width)
        if stride > 1:
            layer = self.network.add_deconvolution_nd(x, len(bias), (1, width), weight, bias)
            layer.stride_nd = (1, stride)
            layer.padding_nd = (0, stride // 2)
            return layer.get_output(0)

        padding = dilation * (width - 1) // 2
        if reflect:

            def gather(indices):
                index = self.constant(np.array(indices, dtype=np.int32))
                return self.network.add_gather(x, index, 3).get_output(0)

            samples = x.shape[3]
            x = self.concat(
                [gather([3, 2, 1]), x, gather([samples - 2, samples - 3, samples - 4])],
                3,
            )
            padding = 0
        layer = self.network.add_convolution_nd(x, len(bias), (1, width), weight, bias)
        layer.padding_nd = (0, padding)
        layer.dilation_nd = (1, dilation)
        return layer.get_output(0)

    def location_variable_conv(self, x, kernels, biases, frames, hop, layer_index):
        trt = self.trt
        channels = HIDDEN_CHANNELS
        gates = 2 * channels
        samples = frames * hop
        # Keep the three sample offsets next to their channel. The matmul
        # contracts [channel, offset] against this frame's predicted kernels.
        zero = self.constant(np.zeros((1, channels, 1, 1), dtype=np.float32))
        padded = self.concat([zero, x, zero], 3)
        patches = []
        for tap in range(3):
            part = self.slice(padded, (0, 0, 0, tap), (1, channels, 1, samples))
            part = self.shuffle(part, (channels, frames, hop, 1), after=(1, 2, 0, 3))
            patches.append(part)
        patch_matrix = self.shuffle(self.concat(patches, 3), (frames, hop, channels * 3))

        size = channels * gates * 3
        group = self.slice(kernels, (0, layer_index * size, 0, 0), (1, size, 1, frames))
        group = self.shuffle(group, (channels, gates, 3, frames), after=(3, 0, 2, 1))
        kernel_matrix = self.shuffle(group, (frames, channels * 3, gates))
        matrix_op = trt.MatrixOperation.NONE
        output = self.network.add_matrix_multiply(
            patch_matrix, matrix_op, kernel_matrix, matrix_op
        ).get_output(0)

        bias = self.slice(biases, (0, layer_index * gates, 0, 0), (1, gates, 1, frames))
        bias = self.shuffle(bias, (gates, 1, frames), after=(2, 1, 0))
        output = self.binary(output, bias, trt.ElementWiseOperation.SUM)
        return self.shuffle(output, (1, gates, 1, samples), before=(2, 0, 1))

    def residual_stage(self, x, mel, frames, stage, hop):
        act = self.trt.ActivationType
        op = self.trt.ElementWiseOperation
        name = f"resblocks.{stage}"
        predictor = f"{name}.kernel_predictor"
        x = self.conv(self.activate(x, act.LEAKY_RELU), f"{name}.convt_pre", stride=STRIDES[stage])

        condition = self.activate(self.conv(mel, f"{predictor}.input_conv"), act.LEAKY_RELU)
        for layer in range(3):
            residual = condition
            for part in ("conv1", "conv2"):
                conv = f"{predictor}.resblocks.{layer}.{part}"
                condition = self.activate(self.conv(condition, conv), act.LEAKY_RELU)
            condition = self.binary(residual, condition, op.SUM)
        kernels = self.conv(condition, f"{predictor}.kernel_conv")
        biases = self.conv(condition, f"{predictor}.bias_conv")

        for layer, dilation in enumerate(DILATIONS):
            state = self.activate(x, act.LEAKY_RELU)
            state = self.conv(state, f"{name}.resblocks.{layer}.conv", dilation=dilation)
            state = self.activate(state, act.LEAKY_RELU)
            state = self.location_variable_conv(state, kernels, biases, frames, hop, layer)
            shape = (1, HIDDEN_CHANNELS, 1, frames * hop)
            gate = self.slice(state, (0, 0, 0, 0), shape)
            value = self.slice(state, (0, HIDDEN_CHANNELS, 0, 0), shape)
            gated = self.binary(
                self.activate(gate, act.SIGMOID), self.activate(value, act.TANH), op.PROD
            )
            x = self.binary(x, gated, op.SUM)
        return x


def _create_network(trt, builder, weights, frames):
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(trt, network, weights)
    mel = network.add_input("spectrogram", trt.float32, (frames, MEL_BINS))
    noise = network.add_input("noise", trt.float32, (frames, NOISE_CHANNELS))
    mel = graph.shuffle(mel, (1, MEL_BINS, 1, frames), before=(1, 0))
    state = graph.shuffle(noise, (1, NOISE_CHANNELS, 1, frames), before=(1, 0))
    state = graph.conv(state, "conv_pre", reflect=True)
    hop = 1
    for stage, stride in enumerate(STRIDES):
        hop *= stride
        state = graph.residual_stage(state, mel, frames, stage, hop)
    state = graph.activate(state, trt.ActivationType.LEAKY_RELU)
    state = graph.conv(state, "conv_post", reflect=True)
    waveform = graph.shuffle(graph.activate(state, trt.ActivationType.TANH), (frames * hop,))
    waveform.name = "waveform"
    network.mark_output(waveform)
    return network, graph.constants


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("univnet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("univnet does not support max_prefill_tokens")
    if (
        request.family != "univnet"
        or request.task != "spectrogram_to_audio"
        or request.backend != "trt"
        or request.precision != "fp32"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("UnivNet requires single-device FP32 spectrogram_to_audio with TensorRT")
    frames = validate_frames(
        256 if request.max_sequence_length is None else request.max_sequence_length
    )
    weights = load_weights(Path(request.model_dir))

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network, constants = _create_network(trt, builder, weights, frames)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    plan = builder.build_serialized_network(network, options)
    constants.clear()
    if plan is None:
        raise RuntimeError("UnivNet engine build failed")
    writer.set_header(family="univnet", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_json("runtime.json", frames)
