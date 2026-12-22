# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strongly typed FP32 or FP16 TensorRT graphs for X-Codec HuBERT General."""

import numpy as np
import tensorrt as trt

from .profile import (
    ACOUSTIC_SIZE,
    ACOUSTIC_STRIDES,
    CODEBOOK_SIZE,
    CODEBOOKS,
    FEATURE_KERNELS,
    FEATURE_STRIDES,
    HEAD_COUNT,
    HIDDEN_SIZE,
    HOP,
    LAYER_COUNT,
    MAX_SAMPLES,
    NORM_EPS,
    read_tensor,
    weight_normalized_kernel,
)

_OP = trt.ElementWiseOperation
_JOINT = ACOUSTIC_SIZE + HIDDEN_SIZE


class Graph:
    """X-Codec encode or decode network.

    ``precision`` sets the type of the acoustic and semantic convolutions, the HuBERT
    feature extractor and transformer and the activations between them (``fp32`` or
    ``fp16``). Normalization statistics, the HuBERT hidden-state average, the ``fc`` and
    ``fc2`` projections, the residual vector quantizer and the engine input and output
    stay float32 in both precisions.
    """

    def __init__(self, network, weights, precision="fp32"):
        self.network = network
        self.weights = weights
        self.storage = []
        self.work = trt.float16 if precision == "fp16" else trt.float32

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.network.add_cast(x, dtype).get_output(0)

    def typed(self, values, like):
        """``values`` as a NumPy array in the type of the tensor ``like``."""
        dtype = np.float16 if like.dtype == trt.float16 else np.float32
        array = np.asarray(values, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError(f"X-Codec constant overflows {np.dtype(dtype).name}")
        return array

    def weight(self, name, shape):
        return read_tensor(self.weights, name, shape)

    def constant(self, values, dtype=None):
        """A constant of ``values`` in ``dtype`` (default: the type of ``values``)."""
        array = np.ascontiguousarray(values, dtype=dtype)
        self.storage.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def binary(self, left, right, op):
        if isinstance(right, (int, float)):
            right = self.constant(self.typed(np.full((1,) * len(left.shape), right), left))
        return self.network.add_elementwise(left, right, op).get_output(0)

    def unary(self, x, op):
        return self.network.add_unary(x, op).get_output(0)

    def reduce(self, x, op, axis):
        return self.network.add_reduce(x, op, 1 << axis, True).get_output(0)

    def reshape(self, x, shape, before=None, after=None):
        shuffle = self.network.add_shuffle(x)
        if before is not None:
            shuffle.first_transpose = before
        shuffle.reshape_dims = shape
        if after is not None:
            shuffle.second_transpose = after
        return shuffle.get_output(0)

    def cat(self, parts, axis):
        layer = self.network.add_concatenation(parts)
        layer.axis = axis
        return layer.get_output(0)

    def activation(self, x, kind):
        layer = self.network.add_activation(x, kind)
        if kind == trt.ActivationType.ELU:
            layer.alpha = 1.0
        return layer.get_output(0)

    def rows(self, x):
        return self.reshape(x, (-1, x.shape[1]), before=(0, 2, 1, 3))

    def frames(self, x):
        return self.reshape(x, (1, x.shape[1], -1, 1), before=(1, 0))

    def matmul(self, lhs, rhs, *, transpose=False):
        right_op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(
            lhs, trt.MatrixOperation.NONE, rhs, right_op
        ).get_output(0)

    def conv(
        self,
        x,
        name,
        out_channels,
        kernel,
        *,
        stride=1,
        pad=0,
        dilation=1,
        groups=1,
        bias=True,
        transpose=False,
        norm_axis=None,
    ):
        in_channels = x.shape[1]
        shape = (
            (in_channels, out_channels, kernel)
            if transpose
            else (out_channels, in_channels // groups, kernel)
        )
        if norm_axis is None or name + ".weight" in self.weights:
            weight = self.weight(name + ".weight", shape)
        else:
            scale_shape = tuple(n if i == norm_axis else 1 for i, n in enumerate(shape))
            g_name, v_name = f"{name}.weight_g", f"{name}.weight_v"
            if g_name not in self.weights and v_name not in self.weights:
                g_name = f"{name}.parametrizations.weight.original0"
                v_name = f"{name}.parametrizations.weight.original1"
            weight = weight_normalized_kernel(
                self.weight(g_name, scale_shape), self.weight(v_name, shape), norm_axis
            )
        bias_values = self.weight(name + ".bias", (out_channels,)) if bias else None
        weight = self.typed(weight, x)
        if bias_values is not None:
            bias_values = self.typed(bias_values, x)
        self.storage.append(weight)
        if bias_values is not None:
            self.storage.append(bias_values)
        create = self.network.add_deconvolution_nd if transpose else self.network.add_convolution_nd
        layer = create(
            x,
            out_channels,
            (kernel, 1),
            trt.Weights(weight[..., None]),
            trt.Weights(bias_values) if bias else trt.Weights(),
        )
        layer.stride_nd = (stride, 1)
        layer.pre_padding = (pad, 0)
        layer.post_padding = (pad - stride % 2 if transpose else pad, 0)
        if not transpose:
            layer.num_groups = groups
            layer.dilation_nd = (dilation, 1)
        return layer.get_output(0)

    def linear(self, x, name, width):
        weight = self.constant(self.typed(self.weight(name + ".weight", (width, x.shape[1])), x))
        bias = self.constant(self.typed(self.weight(name + ".bias", (width,))[None], x))
        return self.binary(self.matmul(x, weight, transpose=True), bias, _OP.SUM)

    def norm(self, x, name, *, group=False):
        # GroupNorm normalizes across the whole clip per channel. The other
        # norms normalize one frame at a time. Both keep FP32 centered moments;
        # the result is in the type of x.
        work = x.dtype
        x = self.cast(x, trt.float32)
        axis = 2 if group else 1
        scale_shape = (1, x.shape[1], 1, 1) if group else (1, x.shape[1])
        mean = self.reduce(x, trt.ReduceOperation.AVG, axis)
        centered = self.binary(x, mean, _OP.SUB)
        variance = self.reduce(
            self.binary(centered, centered, _OP.PROD), trt.ReduceOperation.AVG, axis
        )
        std = self.unary(self.binary(variance, NORM_EPS, _OP.SUM), trt.UnaryOperation.SQRT)
        y = self.binary(centered, std, _OP.DIV)
        weight = self.constant(self.weight(name + ".weight", (x.shape[1],)).reshape(scale_shape))
        bias = self.constant(self.weight(name + ".bias", (x.shape[1],)).reshape(scale_shape))
        return self.cast(self.binary(self.binary(y, weight, _OP.PROD), bias, _OP.SUM), work)

    def snake(self, x, name):
        alpha = self.constant(
            self.typed(self.weight(name + ".alpha", (1, x.shape[1], 1))[..., None], x)
        )
        sine = self.unary(self.binary(x, alpha, _OP.PROD), trt.UnaryOperation.SIN)
        reciprocal = self.unary(self.binary(alpha, 1e-9, _OP.SUM), trt.UnaryOperation.RECIP)
        return self.binary(
            x, self.binary(reciprocal, self.binary(sine, sine, _OP.PROD), _OP.PROD), _OP.SUM
        )

    def acoustic(self, x, *, decode):
        prefix = "acoustic_decoder" if decode else "acoustic_encoder"
        width = 1024 if decode else 64
        x = self.conv(x, prefix + ".conv1", width, 7, pad=3, norm_axis=0)
        for index, stride in enumerate(ACOUSTIC_STRIDES):
            block = f"{prefix}.block.{index}"
            if decode:
                x = self.conv(
                    self.snake(x, block + ".snake1"),
                    block + ".conv_t1",
                    width // 2,
                    2 * stride,
                    stride=stride,
                    pad=(stride + 1) // 2,
                    transpose=True,
                    norm_axis=0,
                )
                width //= 2
            for i, dilation in enumerate((1, 3, 9), 1):
                unit = f"{block}.res_unit{i}"
                z = self.conv(
                    self.snake(x, unit + ".snake1"),
                    unit + ".conv1",
                    width,
                    7,
                    pad=3 * dilation,
                    dilation=dilation,
                    norm_axis=0,
                )
                z = self.conv(
                    self.snake(z, unit + ".snake2"), unit + ".conv2", width, 1, norm_axis=0
                )
                x = self.binary(x, z, _OP.SUM)
            if not decode:
                x = self.conv(
                    self.snake(x, block + ".snake1"),
                    block + ".conv1",
                    width * 2,
                    2 * stride,
                    stride=stride,
                    pad=(stride + 1) // 2,
                    norm_axis=0,
                )
                width *= 2
        # X-Codec's decoder omits DAC's final tanh.
        return self.conv(
            self.snake(x, prefix + ".snake1"),
            prefix + ".conv2",
            1 if decode else ACOUSTIC_SIZE,
            7 if decode else 3,
            pad=3 if decode else 1,
            norm_axis=0,
        )

    def attention(self, x, name):
        size = HIDDEN_SIZE // HEAD_COUNT
        q, k, v = (
            self.reshape(
                self.linear(x, f"{name}.{projection}_proj", HIDDEN_SIZE),
                (-1, HEAD_COUNT, size),
                after=(1, 0, 2),
            )
            for projection in ("q", "k", "v")
        )
        q = self.binary(q, size**-0.5, _OP.PROD)
        softmax = self.network.add_softmax(self.matmul(q, k, transpose=True))
        softmax.axes = 1 << 2
        context = self.matmul(softmax.get_output(0), v)
        return self.linear(
            self.reshape(context, (-1, HIDDEN_SIZE), before=(1, 0, 2)),
            name + ".out_proj",
            HIDDEN_SIZE,
        )

    def hubert(self, x):
        prefix = "semantic_model"
        padding = self.constant(self.typed(np.zeros((1, 1, HOP // 2, 1)), x))
        x = self.cat([padding, x, padding], 2)
        for index, (kernel, stride) in enumerate(
            zip(FEATURE_KERNELS, FEATURE_STRIDES, strict=True)
        ):
            name = f"{prefix}.feature_extractor.conv_layers.{index}"
            x = self.conv(x, name + ".conv", 512, kernel, stride=stride, bias=False)
            if index == 0:
                x = self.norm(x, name + ".layer_norm", group=True)
            x = self.activation(x, trt.ActivationType.GELU_ERF)
        x = self.norm(self.rows(x), prefix + ".feature_projection.layer_norm")
        x = self.linear(x, prefix + ".feature_projection.projection", HIDDEN_SIZE)

        enc = prefix + ".encoder"
        frames = self.frames(x)
        pos = self.conv(
            frames, enc + ".pos_conv_embed.conv", HIDDEN_SIZE, 128, pad=64, groups=16, norm_axis=2
        )
        trim = self.network.add_slice(pos, (0, 0, 0, 0), (1, HIDDEN_SIZE, 1, 1), (1, 1, 1, 1))
        trim.set_input(2, self.network.add_shape(frames).get_output(0))
        pos = self.rows(self.activation(trim.get_output(0), trt.ActivationType.GELU_ERF))
        x = self.norm(self.binary(x, pos, _OP.SUM), enc + ".layer_norm")
        hidden_states = [x]
        for index in range(LAYER_COUNT):
            name = f"{enc}.layers.{index}"
            x = self.norm(
                self.binary(x, self.attention(x, name + ".attention"), _OP.SUM),
                name + ".layer_norm",
            )
            ff = self.linear(x, name + ".feed_forward.intermediate_dense", 3072)
            ff = self.linear(
                self.activation(ff, trt.ActivationType.GELU_ERF),
                name + ".feed_forward.output_dense",
                HIDDEN_SIZE,
            )
            x = self.norm(self.binary(x, ff, _OP.SUM), name + ".final_layer_norm")
            hidden_states.append(x)
        # The extractor averages the input to the transformer and all 12
        # transformer outputs, including its final layer.
        stacked = self.cat(
            [self.reshape(self.cast(h, trt.float32), (1, -1, HIDDEN_SIZE)) for h in hidden_states],
            0,
        )
        return self.frames(
            self.reshape(self.reduce(stacked, trt.ReduceOperation.AVG, 0), (-1, HIDDEN_SIZE))
        )

    def semantic(self, x):
        prefix = "encoder_semantic"
        x = self.conv(x, prefix + ".conv", HIDDEN_SIZE, 3, pad=1, bias=False)
        for index in range(2):
            block = f"{prefix}.conv_blocks.{index}"
            for i in range(2):
                unit = f"{block}.res_units.{i}"
                z = self.conv(
                    self.activation(x, trt.ActivationType.ELU),
                    unit + ".conv1",
                    HIDDEN_SIZE,
                    3,
                    pad=1,
                    bias=False,
                )
                z = self.conv(
                    self.activation(z, trt.ActivationType.ELU),
                    unit + ".conv2",
                    HIDDEN_SIZE,
                    1,
                    bias=False,
                )
                x = self.binary(x, z, _OP.SUM)
            x = self.conv(x, block + ".conv", HIDDEN_SIZE, 3, pad=1)
        return x

    def table(self, index):
        name = f"quantizer.quantizers.{index}.codebook.embed"
        return self.constant(self.weight(name, (CODEBOOK_SIZE, _JOINT)))

    def encode(self, x):
        source = self.cast(x, self.work)
        semantic = self.cast(self.semantic(self.cast(self.hubert(source), self.work)), trt.float32)
        x = self.cat([self.cast(self.acoustic(source, decode=False), trt.float32), semantic], 1)
        residual = self.linear(self.rows(x), "fc", _JOINT)
        codes = []
        for index in range(CODEBOOKS):
            table = self.table(index)
            state_sq = self.reduce(
                self.binary(residual, residual, _OP.PROD), trt.ReduceOperation.SUM, 1
            )
            table_sq = self.reduce(self.binary(table, table, _OP.PROD), trt.ReduceOperation.SUM, 1)
            dot = self.matmul(self.binary(residual, 2, _OP.PROD), table, transpose=True)
            distance = self.binary(
                self.binary(state_sq, dot, _OP.SUB),
                self.reshape(table_sq, (1, CODEBOOK_SIZE)),
                _OP.SUM,
            )
            scores = self.unary(distance, trt.UnaryOperation.NEG)
            best = self.network.add_topk(scores, trt.TopKOperation.MAX, 1, 1 << 1).get_output(1)
            codes.append(self.reshape(best, (1, 1, -1)))
            if index + 1 < CODEBOOKS:
                gathered = self.network.add_gather(table, self.reshape(best, (-1,)), 0).get_output(
                    0
                )
                residual = self.binary(residual, gathered, _OP.SUB)
        return self.cat(codes, 1)

    def decode(self, codes):
        vectors = []
        for index in range(CODEBOOKS):
            select = self.constant([index], np.int32)
            indices = self.network.add_gather(codes, select, 1).get_output(0)
            vectors.append(
                self.network.add_gather(
                    self.table(index), self.reshape(indices, (-1,)), 0
                ).get_output(0)
            )
        quantized = vectors[0]
        for vector in vectors[1:]:
            quantized = self.binary(quantized, vector, _OP.SUM)
        x = self.cast(self.frames(self.linear(quantized, "fc2", ACOUSTIC_SIZE)), self.work)
        return self.reshape(self.cast(self.acoustic(x, decode=True), trt.float32), (1, -1))


def _prepare_network(builder, weights, mode, precision="fp32"):
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    max_frames = (MAX_SAMPLES + HOP - 1) // HOP

    graph = Graph(network, weights, precision)
    if mode == "encode":
        name = "input_values"
        source = network.add_input(name, trt.float32, (1, 1, -1, 1))
        shapes = [(1, 1, frames * HOP, 1) for frames in (1, 50, max_frames)]
        result = graph.encode(source)
        result.name = "audio_codes"
    elif mode == "decode":
        name = "audio_codes"
        source = network.add_input(name, trt.int32, (1, CODEBOOKS, -1))
        shapes = [(1, CODEBOOKS, frames) for frames in (1, 50, max_frames)]
        result = graph.decode(source)
        result.name = "audio_values"
    else:
        raise ValueError(f"Unknown X-Codec graph: {mode}")

    network.mark_output(result)
    profile.set_shape(name, *shapes)
    if [tuple(shape) for shape in profile.get_shape(name)] != shapes:
        raise RuntimeError(f"X-Codec {mode} optimization profile has unexpected shapes")
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError(f"X-Codec {mode} optimization profile was rejected")
    return graph, config


def compile_engines(weights, verbose, precision="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # Validate every required tensor in both networks before the first tactic build.
    prepared = {
        mode: _prepare_network(builder, weights, mode, precision) for mode in ("encode", "decode")
    }
    for mode, (graph, config) in prepared.items():
        plan = builder.build_serialized_network(graph.network, config)
        if plan is None:
            raise RuntimeError(f"X-Codec {mode} TensorRT build failed")
        yield mode, bytes(plan)
