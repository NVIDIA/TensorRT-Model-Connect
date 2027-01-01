# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VITS text conditioning, stochastic durations, residual flows, and HiFi-GAN."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from .support import PRECISIONS


class Graph:
    def __init__(self, network, config, weights, capacity):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.constants = []
        # Floating-point type of constants, convolution weights and activations.
        self.dtype = np.float32

    def constant(self, value, dtype=None):
        value = np.array(value, dtype=self.dtype if dtype is None else dtype, order="C")
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def binary(self, x, y, op=trt.ElementWiseOperation.SUM):
        if isinstance(y, (float, int)):
            y = self.constant(np.full((1,) * len(x.shape), y))
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def div(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

    def unary(self, x, op):
        return self.n.add_unary(x, op).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def concat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, start, size, (1,) * len(size)).get_output(0)

    def channels(self, x, first, count):
        length = x.shape[2]
        layer = self.n.add_slice(x, (0, first, 0), (1, count, max(length, 1)), (1, 1, 1))
        if length < 0:
            shape = self.n.add_shape(x).get_output(0)
            length_tensor = self.n.add_gather(shape, self.constant([2], np.int32), 0).get_output(0)
            layer.set_input(2, self.concat([self.constant([1, count], np.int64), length_tensor], 0))
        return layer.get_output(0)

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)

    def activation(self, x, kind, alpha=None):
        if kind == trt.ActivationType.LEAKY_RELU:
            # Preserve the reference's comparison and negative-branch multiply.
            positive = self.binary(x, 0, trt.ElementWiseOperation.GREATER)
            return self.n.add_select(positive, x, self.mul(x, alpha)).get_output(0)
        layer = self.n.add_activation(x, kind)
        if alpha is not None:
            layer.alpha = alpha
        return layer.get_output(0)

    def gelu(self, x):
        erf = self.unary(self.div(x, math.sqrt(2)), trt.UnaryOperation.ERF)
        return self.mul(self.mul(x, 0.5), self.add(erf, 1))

    def norm(self, x, name, epsilon=1e-5):
        mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, 2, True).get_output(0)
        centered = self.sub(x, mean)
        variance = self.n.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, 2, True
        ).get_output(0)
        normalized = self.div(
            centered, self.unary(self.add(variance, epsilon), trt.UnaryOperation.SQRT)
        )
        normalized = self.mul(normalized, self.constant(self.w[name + ".weight"].reshape(1, -1, 1)))
        return self.add(normalized, self.constant(self.w[name + ".bias"].reshape(1, -1, 1)))

    def linear(self, x, name):
        width, length = x.shape[1], x.shape[2]
        values = self.reshape(x, (width, length), (1, 0))
        values = self.n.add_matrix_multiply(
            values,
            trt.MatrixOperation.NONE,
            self.constant(self.w[name + ".weight"]),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if name + ".bias" in self.w:
            values = self.add(values, self.constant(self.w[name + ".bias"].reshape(1, -1)))
        out = self.w[name + ".weight"].shape[0]
        return self.reshape(values, (1, length, out), (0, 2, 1))

    def conv(self, x, name, dilation=1, groups=1, stride=1, transpose=False, padding=None):
        weights = np.ascontiguousarray(self.w[name + ".weight"], dtype=self.dtype)
        length, kernel = x.shape[2], weights.shape[-1]
        inputs = self.reshape(x, (1, x.shape[1], length, 1))
        output_channels = weights.shape[1] * groups if transpose else weights.shape[0]
        bias = np.ascontiguousarray(
            self.w.get(name + ".bias", np.zeros(output_channels)), dtype=self.dtype
        )
        self.constants.extend((weights, bias))
        operation = self.n.add_deconvolution_nd if transpose else self.n.add_convolution_nd
        layer = operation(
            inputs,
            output_channels,
            (kernel, 1),
            trt.Weights(weights.reshape(*weights.shape, 1)),
            trt.Weights(bias),
        )
        layer.num_groups = groups
        layer.stride_nd = (stride, 1)
        layer.padding_nd = (
            ((kernel - stride) // 2 if transpose else (kernel - 1) * dilation // 2)
            if padding is None
            else padding,
            0,
        )
        if not transpose:
            layer.dilation_nd = (dilation, 1)
        result = layer.get_output(0)
        return self.reshape(result, (1, output_channels, -1))

    def attention(self, x, mask, name):
        c, length = self.c, self.capacity
        heads, width = c["num_attention_heads"], c["hidden_size"]
        dim = width // heads
        q = self.mul(self.linear(x, name + ".q_proj"), dim**-0.5)
        k, v = (self.linear(x, name + "." + part + "_proj") for part in ("k", "v"))

        def split(value):
            value = self.reshape(value, (width, length), (1, 0))
            return self.reshape(value, (length, heads, dim), (1, 0, 2))

        q, k, v = split(q), split(k), split(v)
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        window = c["window_size"]

        def relative(kind):
            value = self.w[name + ".emb_rel_" + kind]
            pad = max(length - window - 1, 0)
            value = np.pad(value, ((0, 0), (pad, pad), (0, 0)))
            first = max(window + 1 - length, 0)
            return self.constant(value[:, first : first + 2 * length - 1])

        relative_scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, relative("k"), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        relative_scores = self.concat(
            [relative_scores, self.constant(np.zeros((heads, length, 1)))], 2
        )
        relative_scores = self.reshape(relative_scores, (heads, length * 2 * length))
        relative_scores = self.concat(
            [relative_scores, self.constant(np.zeros((heads, length - 1)))], 1
        )
        relative_scores = self.reshape(relative_scores, (heads, length + 1, 2 * length - 1))
        scores = self.add(
            scores, self.slice(relative_scores, (0, 0, length - 1), (heads, length, length))
        )
        inactive = self.binary(mask, 0, trt.ElementWiseOperation.EQUAL)
        attention_mask = self.n.add_select(
            inactive,
            self.constant(np.full((1, 1, length), np.finfo(np.float32).min)),
            self.constant(np.zeros((1, 1, length))),
        ).get_output(0)
        softmax = self.n.add_softmax(self.add(scores, attention_mask))
        softmax.axes = 4
        probabilities = softmax.get_output(0)
        output = self.n.add_matrix_multiply(
            probabilities, trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        relative_probabilities = self.concat(
            [probabilities, self.constant(np.zeros((heads, length, length - 1)))], 2
        )
        relative_probabilities = self.reshape(
            relative_probabilities, (heads, length * (2 * length - 1))
        )
        relative_probabilities = self.concat(
            [self.constant(np.zeros((heads, length))), relative_probabilities], 1
        )
        relative_probabilities = self.reshape(relative_probabilities, (heads, length, 2 * length))
        relative_probabilities = self.slice(
            relative_probabilities, (0, 0, 1), (heads, length, 2 * length - 1)
        )
        relative_output = self.n.add_matrix_multiply(
            relative_probabilities,
            trt.MatrixOperation.NONE,
            relative("v"),
            trt.MatrixOperation.NONE,
        ).get_output(0)
        output = self.add(output, relative_output)
        output = self.reshape(output, (heads, length, dim), (1, 0, 2))
        output = self.reshape(output, (1, length, width), (0, 2, 1))
        return self.linear(output, name + ".out_proj")

    def text_encoder(self, ids, mask):
        c, length = self.c, self.capacity
        embeddings = self.n.add_gather(
            self.constant(self.w["text_encoder.embed_tokens.weight"]), ids, 0
        ).get_output(0)
        hidden = self.reshape(embeddings, (1, length, c["hidden_size"]), (0, 2, 1))
        hidden = self.mul(self.mul(hidden, math.sqrt(c["hidden_size"])), mask)
        for index in range(c["num_hidden_layers"]):
            prefix = f"text_encoder.encoder.layers.{index}"
            hidden = self.norm(
                self.add(hidden, self.attention(hidden, mask, prefix + ".attention")),
                prefix + ".layer_norm",
                c["layer_norm_eps"],
            )
            feed = self.conv(self.mul(hidden, mask), prefix + ".feed_forward.conv_1")
            feed = self.activation(feed, trt.ActivationType.RELU)
            feed = self.mul(self.conv(self.mul(feed, mask), prefix + ".feed_forward.conv_2"), mask)
            hidden = self.norm(
                self.add(hidden, feed), prefix + ".final_layer_norm", c["layer_norm_eps"]
            )
        hidden = self.mul(hidden, mask)
        stats = self.mul(self.conv(hidden, "text_encoder.project"), mask)
        means, logs = (self.channels(stats, first, c["flow_size"]) for first in (0, c["flow_size"]))
        return hidden, means, logs

    def dds(self, x, mask, name, condition=None):
        if condition is not None:
            x = self.add(x, condition)
        for index in range(self.c["depth_separable_num_layers"]):
            hidden = self.conv(
                self.mul(x, mask),
                name + f".convs_dilated.{index}",
                dilation=self.c["duration_predictor_kernel_size"] ** index,
                groups=self.c["hidden_size"],
            )
            hidden = self.gelu(self.norm(hidden, name + f".norms_1.{index}"))
            hidden = self.conv(hidden, name + f".convs_pointwise.{index}")
            hidden = self.gelu(self.norm(hidden, name + f".norms_2.{index}"))
            x = self.add(x, hidden)
        return self.mul(x, mask)

    def columns(self, x, first, count):
        return self.slice(x, (0, first), (self.capacity, count))

    def spline_inverse(self, inputs, parameters):
        bins, tail, length = (
            self.c["duration_predictor_flow_bins"],
            self.c["duration_predictor_tail_bound"],
            self.capacity,
        )
        parameters = self.reshape(parameters, (3 * bins - 1, length), (1, 0))
        widths = self.div(self.columns(parameters, 0, bins), math.sqrt(self.c["hidden_size"]))
        heights = self.div(self.columns(parameters, bins, bins), math.sqrt(self.c["hidden_size"]))
        derivatives = self.columns(parameters, 2 * bins, bins - 1)
        boundary = self.constant(np.full((length, 1), np.log(np.expm1(1 - 1e-3))))
        derivatives = self.concat([boundary, derivatives, boundary], 1)
        softplus = self.n.add_activation(derivatives, trt.ActivationType.SOFTPLUS)
        softplus.alpha = softplus.beta = 1.0
        derivatives = self.add(softplus.get_output(0), 1e-3)
        lower = self.constant(np.full((length, 1), -tail))
        upper = self.constant(np.full((length, 1), tail))

        def cumulative(values):
            probabilities = self.n.add_softmax(values)
            probabilities.axes = 2
            values = self.add(self.mul(probabilities.get_output(0), 1 - 1e-3 * bins), 1e-3)
            total = self.n.add_cumulative(
                values, self.constant(1, np.int32), trt.CumulativeOperation.SUM, False, False
            ).get_output(0)
            total = self.add(self.mul(total, 2 * tail), -tail)
            return self.concat([lower, self.columns(total, 0, bins - 1), upper], 1)

        cumwidths, cumheights = cumulative(widths), cumulative(heights)
        widths = self.sub(self.columns(cumwidths, 1, bins), self.columns(cumwidths, 0, bins))
        heights = self.sub(self.columns(cumheights, 1, bins), self.columns(cumheights, 0, bins))
        original = self.reshape(inputs, (length, 1))
        inside = self.binary(
            self.binary(original, -tail, trt.ElementWiseOperation.GREATER),
            self.binary(original, tail, trt.ElementWiseOperation.LESS),
            trt.ElementWiseOperation.AND,
        )
        # Evaluate the inverse at the first valid knot for identity-tail inputs.
        safe = self.n.add_select(inside, original, lower).get_output(0)
        lows = self.columns(cumheights, 0, bins)
        highs = self.columns(cumheights, 1, bins)
        above = self.unary(
            self.binary(safe, lows, trt.ElementWiseOperation.LESS), trt.UnaryOperation.NOT
        )
        below = self.binary(safe, highs, trt.ElementWiseOperation.LESS)
        chosen = self.binary(above, below, trt.ElementWiseOperation.AND)
        chosen = self.n.add_cast(chosen, trt.float32).get_output(0)

        def select(values):
            return self.n.add_reduce(
                self.mul(values, chosen), trt.ReduceOperation.SUM, 2, True
            ).get_output(0)

        start_x = select(self.columns(cumwidths, 0, bins))
        start_y = select(lows)
        width = select(widths)
        height = select(heights)
        delta = select(self.div(heights, widths))
        first_d = select(self.columns(derivatives, 0, bins))
        last_d = select(self.columns(derivatives, 1, bins))
        intermediate1 = self.sub(self.add(first_d, last_d), self.mul(delta, 2))
        intermediate2 = self.sub(safe, start_y)
        intermediate3 = self.mul(intermediate2, intermediate1)
        a = self.add(self.mul(height, self.sub(delta, first_d)), intermediate3)
        b = self.sub(self.mul(height, first_d), intermediate3)
        c = self.mul(self.unary(delta, trt.UnaryOperation.NEG), intermediate2)
        discriminant = self.sub(self.mul(b, b), self.mul(self.mul(a, 4), c))
        root = self.div(
            self.mul(c, 2),
            self.sub(
                self.unary(b, trt.UnaryOperation.NEG),
                self.unary(discriminant, trt.UnaryOperation.SQRT),
            ),
        )
        output = self.add(self.mul(root, width), start_x)
        output = self.n.add_select(inside, output, original).get_output(0)
        return self.reshape(output, (1, 1, length))

    def duration_predictor(self, hidden, mask, noise):
        prefix = "duration_predictor"
        condition = self.conv(hidden, prefix + ".conv_pre")
        condition = self.dds(condition, mask, prefix + ".conv_dds")
        condition = self.mul(self.conv(condition, prefix + ".conv_proj"), mask)
        latents = self.mul(noise, self.c["noise_scale_duration"])
        flows = list(range(self.c["duration_predictor_num_flows"], 0, -1))
        # The published reverse path omits the first convolutional flow.
        for index in flows[:-1]:
            latents = self.concat([self.channels(latents, 1, 1), self.channels(latents, 0, 1)], 1)
            first, second = self.channels(latents, 0, 1), self.channels(latents, 1, 1)
            name = prefix + f".flows.{index}"
            params = self.conv(first, name + ".conv_pre")
            params = self.dds(params, mask, name + ".conv_dds", condition)
            params = self.mul(self.conv(params, name + ".conv_proj"), mask)
            second = self.spline_inverse(second, params)
            latents = self.mul(self.concat([first, second], 1), mask)
        latents = self.concat([self.channels(latents, 1, 1), self.channels(latents, 0, 1)], 1)
        translate = self.constant(self.w[prefix + ".flows.0.translate"].reshape(1, 2, 1))
        scale = self.unary(
            self.constant(-self.w[prefix + ".flows.0.log_scale"].reshape(1, 2, 1)),
            trt.UnaryOperation.EXP,
        )
        latents = self.mul(self.mul(self.sub(latents, translate), scale), mask)
        return self.channels(latents, 0, 1)

    def wavenet(self, inputs, mask, name):
        width = self.c["hidden_size"]
        output = None
        layers = self.c["prior_encoder_num_wavenet_layers"]
        for index in range(layers):
            hidden = self.conv(
                inputs,
                name + f".in_layers.{index}",
                dilation=self.c["wavenet_dilation_rate"] ** index,
            )
            acts = self.mul(
                self.activation(self.channels(hidden, 0, width), trt.ActivationType.TANH),
                self.activation(self.channels(hidden, width, width), trt.ActivationType.SIGMOID),
            )
            acts = self.conv(acts, name + f".res_skip_layers.{index}")
            if index + 1 < layers:
                inputs = self.mul(self.add(inputs, self.channels(acts, 0, width)), mask)
                acts = self.channels(acts, width, width)
            output = acts if output is None else self.add(output, acts)
        return self.mul(output, mask)

    def prior_flow(self, latents, mask):
        half = self.c["flow_size"] // 2
        for index in reversed(range(self.c["prior_encoder_num_flows"])):
            # The source flips the complete channel axis, including each half.
            reverse_indices = self.constant(np.arange(self.c["flow_size"] - 1, -1, -1), np.int32)
            latents = self.n.add_gather(latents, reverse_indices, 1).get_output(0)
            first, second = self.channels(latents, 0, half), self.channels(latents, half, half)
            prefix = f"flow.flows.{index}"
            hidden = self.mul(self.conv(first, prefix + ".conv_pre"), mask)
            hidden = self.wavenet(hidden, mask, prefix + ".wavenet")
            mean = self.mul(self.conv(hidden, prefix + ".conv_post"), mask)
            second = self.mul(self.sub(second, mean), mask)
            latents = self.concat([first, second], 1)
        return latents

    def vocoder(self, x):
        c = self.c
        x = self.conv(x, "decoder.conv_pre")
        kernels = len(c["resblock_kernel_sizes"])
        for index, stride in enumerate(c["upsample_rates"]):
            x = self.activation(x, trt.ActivationType.LEAKY_RELU, c["leaky_relu_slope"])
            x = self.conv(x, f"decoder.upsampler.{index}", stride=stride, transpose=True)
            total = None
            for block in range(kernels):
                hidden = x
                prefix = f"decoder.resblocks.{index * kernels + block}"
                for layer, dilation in enumerate(c["resblock_dilation_sizes"][block]):
                    residual = hidden
                    hidden = self.activation(
                        hidden, trt.ActivationType.LEAKY_RELU, c["leaky_relu_slope"]
                    )
                    hidden = self.conv(hidden, prefix + f".convs1.{layer}", dilation=dilation)
                    hidden = self.activation(
                        hidden, trt.ActivationType.LEAKY_RELU, c["leaky_relu_slope"]
                    )
                    hidden = self.conv(hidden, prefix + f".convs2.{layer}")
                    hidden = self.add(hidden, residual)
                total = hidden if total is None else self.add(total, hidden)
            x = self.div(total, kernels)
        x = self.activation(x, trt.ActivationType.LEAKY_RELU, 0.01)
        return self.activation(self.conv(x, "decoder.conv_post"), trt.ActivationType.TANH)


def load_weights(root):
    import torch
    from transformers import VitsModel

    model, info = VitsModel.from_pretrained(
        root,
        dtype=torch.float32,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError("vits checkpoint has missing or mismatched model tensors")
    weights = {
        name: value.detach().float().cpu().numpy()
        for name, value in model.named_parameters()
        if ".parametrizations." not in name
    }
    # Materialize the published CPU weight-normalization parametrizations once.
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
            weights[name + ".weight"] = module.weight.detach().float().cpu().numpy()
    return weights


def compile_engine(config, weights, capacity, mode, verbose=False, precision="fp32"):
    if precision not in PRECISIONS:
        raise ValueError("vits engines support fp16 and fp32")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    graph = Graph(network, config, weights, capacity)
    if mode == "conditioning":
        ids = network.add_input("input_ids", trt.int32, (1, capacity))
        mask = network.add_input("input_mask", trt.float32, (1, 1, capacity))
        noise = network.add_input("duration_noise", trt.float32, (1, 2, capacity))
        hidden, means, logs = graph.text_encoder(ids, mask)
        log_duration = graph.duration_predictor(hidden, mask, noise)
        durations = graph.unary(
            graph.mul(
                graph.mul(graph.unary(log_duration, trt.UnaryOperation.EXP), mask),
                1 / config["speaking_rate"],
            ),
            trt.UnaryOperation.CEIL,
        )
        for tensor, name in (
            (hidden, "hidden"),
            (means, "prior_means"),
            (logs, "prior_logs"),
            (log_duration, "log_duration"),
            (durations, "durations"),
        ):
            graph.output(tensor, name)
    elif mode == "synthesis":
        channels = config["flow_size"]
        means = network.add_input("means", trt.float32, (1, channels, -1))
        logs = network.add_input("logs", trt.float32, (1, channels, -1))
        noise = network.add_input("noise", trt.float32, (1, channels, -1))
        mask = network.add_input("output_mask", trt.float32, (1, 1, -1))
        for tensor in (means, logs, noise, mask):
            tensor.set_dimension_name(2, "frames")
        latents = graph.add(
            means,
            graph.mul(
                graph.mul(noise, graph.unary(logs, trt.UnaryOperation.EXP)), config["noise_scale"]
            ),
        )
        if precision == "fp16":
            # Prior sampling stays FP32; the flows and HiFi-GAN run in fp16.
            latents = network.add_cast(latents, trt.float16).get_output(0)
            mask = network.add_cast(mask, trt.float16).get_output(0)
            graph.dtype = np.float16
        spectrogram = graph.mul(graph.prior_flow(latents, mask), mask)
        waveform = graph.vocoder(spectrogram)
        if precision == "fp16":
            # FP32 outputs keep the native runtime unchanged.
            spectrogram, waveform = (
                network.add_cast(value, trt.float32).get_output(0)
                for value in (spectrogram, waveform)
            )
        graph.output(spectrogram, "spectrogram")
        graph.output(waveform, "waveform")
    else:
        raise ValueError("vits unknown engine stage")
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if mode == "synthesis":
        profile = builder.create_optimization_profile()
        for name, width in (
            ("means", channels),
            ("logs", channels),
            ("noise", channels),
            ("output_mask", 1),
        ):
            profile.set_shape(name, (1, width, 1), (1, width, 128), (1, width, 1024))
        options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("vits TensorRT engine build failed")
    return bytes(plan)


def validate_config(config):
    if config.get("model_type") != "vits" or config.get("hidden_act") != "relu":
        raise ValueError("vits requires the VITS ReLU text encoder")
    if config.get("num_speakers") != 1 or config.get("speaker_embedding_size") != 0:
        raise ValueError("vits selected profile supports one unconditioned speaker")
    if (
        not config.get("use_stochastic_duration_prediction")
        or config.get("depth_separable_channels") != 2
    ):
        raise ValueError("vits requires the two-channel stochastic duration predictor")
    for name in (
        "hidden_size",
        "flow_size",
        "num_hidden_layers",
        "num_attention_heads",
        "ffn_dim",
        "vocab_size",
        "window_size",
        "prior_encoder_num_flows",
        "prior_encoder_num_wavenet_layers",
        "duration_predictor_num_flows",
        "depth_separable_num_layers",
        "sampling_rate",
    ):
        if not isinstance(config.get(name), int) or config[name] <= 0:
            raise ValueError(f"vits invalid {name}")
    if config["hidden_size"] % config["num_attention_heads"] or config["flow_size"] % 2:
        raise ValueError("vits invalid attention or coupling channel geometry")
    for name in ("ffn_kernel_size", "wavenet_kernel_size", "duration_predictor_kernel_size"):
        if config[name] <= 0 or config[name] % 2 != 1:
            raise ValueError("vits requires odd same-padding convolution kernels")
    if not 2 <= config["duration_predictor_flow_bins"] < 1000:
        raise ValueError("vits invalid spline bin count")
    for name in (
        "noise_scale",
        "noise_scale_duration",
        "speaking_rate",
        "duration_predictor_tail_bound",
        "layer_norm_eps",
    ):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"vits invalid {name}")
    if len(config["upsample_rates"]) != len(config["upsample_kernel_sizes"]):
        raise ValueError("vits mismatched vocoder stages")
    for rate, kernel in zip(config["upsample_rates"], config["upsample_kernel_sizes"]):
        if rate <= 0 or kernel < rate or (kernel - rate) % 2:
            raise ValueError("vits invalid transpose-convolution geometry")
    if not config["resblock_kernel_sizes"]:
        raise ValueError("vits requires at least one vocoder residual block")
    if len(config["resblock_kernel_sizes"]) != len(config["resblock_dilation_sizes"]):
        raise ValueError("vits mismatched vocoder residual blocks")
    if any(kernel <= 0 or kernel % 2 != 1 for kernel in config["resblock_kernel_sizes"]):
        raise ValueError("vits requires odd residual convolution kernels")
    return config


def tokenizer_vocabulary(root):
    tokenizer = json.loads((root / "tokenizer_config.json").read_text())
    expected = {
        "language": "eng",
        "is_uroman": False,
        "phonemize": False,
        "add_blank": True,
        "normalize": True,
        "pad_token": "k",
    }
    if any(tokenizer.get(name) != value for name, value in expected.items()):
        raise ValueError("vits requires the published English MMS character normalization")
    vocab = json.loads((root / "vocab.json").read_text())
    if (
        not isinstance(vocab, dict)
        or len(vocab) != 38
        or "" in vocab
        or any(type(token_id) is not int for token_id in vocab.values())
        or set(vocab.values()) != set(range(38))
        or vocab.get("k") != 0
        or " " not in vocab
    ):
        raise ValueError("vits invalid English MMS vocabulary")
    return vocab


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("vits does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("vits does not support max_prefill_tokens")
    if (
        request.task != "text_to_speech"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError("vits requires text_to_speech, precision=fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"vits does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("vits does not support quantization")
    root = Path(request.model_dir)
    from transformers import VitsConfig

    config = validate_config(VitsConfig.from_pretrained(root, trust_remote_code=False).to_dict())
    capacity = request.max_sequence_length or 128
    if not 3 <= capacity <= 512:
        raise ValueError("vits token capacity must be between 3 and 512")
    vocab = tokenizer_vocabulary(root)
    weights = load_weights(root)
    if max(vocab.values()) >= weights["text_encoder.embed_tokens.weight"].shape[0]:
        raise ValueError("vits tokenizer ID exceeds the checkpoint embedding table")
    writer.set_header(family="vits", task=request.task, backend=request.backend)
    # Conditioning stays FP32 in every build: its integer durations (ceil) set the
    # waveform length, and it is a small share of the request time.
    for mode, precision in (("conditioning", "fp32"), ("synthesis", request.precision)):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(config, weights, capacity, mode, request.verbose, precision),
        )
    writer.add_json("tokenizer.json", vocab)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "token_capacity": capacity,
            "flow_size": config["flow_size"],
            "max_frames": 1024,
            "sample_rate": config["sampling_rate"],
            "upsample_factor": math.prod(config["upsample_rates"]),
        },
    )
