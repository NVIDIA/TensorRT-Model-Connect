# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 NeuCodec decoder topology, including graph-owned ISTFT reconstruction."""

import numpy as np
import tensorrt as trt

from .config import fsq_codebook, istft_constants


def decoder_graph(net, weights, config, frames):
    def constant(value):
        value = np.ascontiguousarray(value, dtype=np.float32)
        return net.add_constant(value.shape, value).get_output(0)

    def binary(a, b, operation):
        return net.add_elementwise(a, b, operation).get_output(0)

    def add(a, b):
        return binary(a, b, trt.ElementWiseOperation.SUM)

    def multiply(a, b):
        return binary(a, b, trt.ElementWiseOperation.PROD)

    def unary(x, operation):
        return net.add_unary(x, operation).get_output(0)

    def reshape(x, shape):
        layer = net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(x, order):
        layer = net.add_shuffle(x)
        layer.first_transpose = order
        return layer.get_output(0)

    def concatenate(xs, axis):
        layer = net.add_concatenation(xs)
        layer.axis = axis
        return layer.get_output(0)

    def matmul(a, b, transposed=False):
        return net.add_matrix_multiply(
            a,
            trt.MatrixOperation.NONE,
            b,
            trt.MatrixOperation.TRANSPOSE if transposed else trt.MatrixOperation.NONE,
        ).get_output(0)

    def linear(x, name):
        result = matmul(x, constant(weights[name + ".weight"]), transposed=True)
        if name + ".bias" in weights:
            result = add(result, constant(weights[name + ".bias"][None, :]))
        return result

    def silu(x):
        return multiply(x, net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def normalize(x, axes, epsilon, *, centered):
        if centered:
            mean = net.add_reduce(x, trt.ReduceOperation.AVG, axes, True).get_output(0)
            x = binary(x, mean, trt.ElementWiseOperation.SUB)
        variance = net.add_reduce(multiply(x, x), trt.ReduceOperation.AVG, axes, True).get_output(0)
        inv = unary(
            add(variance, constant(np.full((1,) * len(x.shape), epsilon))), trt.UnaryOperation.SQRT
        )
        return binary(x, inv, trt.ElementWiseOperation.DIV)

    def rms_norm(x, name):
        return multiply(
            normalize(x, 2, config.epsilon, centered=False),
            constant(weights[name + ".weight"][None, :]),
        )

    def group_norm(x, name):
        # PyTorch GroupNorm reduces over each group's channels AND the full time axis.
        x = reshape(transpose(x, (1, 0)), (32, config.hidden // 32 * frames))
        x = normalize(x, 2, 1e-6, centered=True)
        x = transpose(reshape(x, (config.hidden, frames)), (1, 0))
        return add(
            multiply(x, constant(weights[name + ".weight"][None, :])),
            constant(weights[name + ".bias"][None, :]),
        )

    def conv(x, name):
        weight = weights[name + ".weight"]
        channels, inputs, kernel = weight.shape
        x = reshape(transpose(x, (1, 0)), (1, inputs, 1, frames))
        layer = net.add_convolution_nd(
            x,
            channels,
            (1, kernel),
            weight.reshape(channels, inputs, 1, kernel),
            weights[name + ".bias"],
        )
        layer.padding_nd = (0, kernel // 2)
        return transpose(reshape(layer.get_output(0), (channels, frames)), (1, 0))

    def resnet(x, prefix):
        residual = x
        for index in (1, 2):
            x = conv(silu(group_norm(x, f"{prefix}.norm{index}")), f"{prefix}.conv{index}")
        return add(residual, x)

    codes = net.add_input("codes", trt.int32, (1, frames))
    ids = reshape(codes, (frames,))
    hidden = net.add_gather(constant(fsq_codebook(config.levels)), ids, 0).get_output(0)
    hidden = linear(hidden, "quantizer.project_out")
    hidden = conv(linear(hidden, "acoustic_decoder.fc"), "acoustic_decoder.embed")
    for index in range(2):
        hidden = resnet(hidden, f"acoustic_decoder.prior_net.{index}")

    # Upstream rotates by HEAD index, constant across time. Preserve this
    # unusual convention rather than substituting sequence-position RoPE.
    inv_freq = 1.0 / config.rope_theta ** (
        np.arange(0, config.head_dim, 2, dtype=np.float32) / config.head_dim
    )
    angles = np.arange(config.heads, dtype=np.float32)[:, None] * inv_freq[None, :]
    angles = np.concatenate((angles, angles), axis=-1)[:, None, :]
    cosine, sine = constant(np.cos(angles)), constant(np.sin(angles))

    def heads(x):
        return transpose(reshape(x, (frames, config.heads, config.head_dim)), (1, 0, 2))

    def rotary(x):
        half = config.head_dim // 2
        a = net.add_slice(x, (0, 0, 0), (config.heads, frames, half), (1, 1, 1)).get_output(0)
        b = net.add_slice(x, (0, 0, half), (config.heads, frames, half), (1, 1, 1)).get_output(0)
        rotated = concatenate([unary(b, trt.UnaryOperation.NEG), a], 2)
        return add(multiply(x, cosine), multiply(rotated, sine))

    for index in range(config.layers):
        prefix = f"acoustic_decoder.layers.{index}"
        normalized = rms_norm(hidden, prefix + ".input_layernorm")
        query = rotary(heads(linear(normalized, prefix + ".self_attn.q_proj")))
        key = rotary(heads(linear(normalized, prefix + ".self_attn.k_proj")))
        value = heads(linear(normalized, prefix + ".self_attn.v_proj"))
        scores = multiply(
            matmul(query, key, transposed=True), constant(np.full((1, 1, 1), config.head_dim**-0.5))
        )
        softmax = net.add_softmax(scores)
        softmax.axes = 4
        attended = reshape(
            transpose(matmul(softmax.get_output(0), value), (1, 0, 2)), (frames, config.hidden)
        )
        hidden = add(hidden, linear(attended, prefix + ".self_attn.o_proj"))
        inner = rms_norm(hidden, prefix + ".post_attention_layernorm")
        hidden = add(hidden, linear(silu(linear(inner, prefix + ".mlp.fc1")), prefix + ".mlp.fc2"))
    for index in range(2):
        hidden = resnet(hidden, f"acoustic_decoder.post_net.{index}")
    hidden = normalize(hidden, 2, 1e-6, centered=True)
    hidden = add(
        multiply(hidden, constant(weights["acoustic_decoder.norm.weight"][None, :])),
        constant(weights["acoustic_decoder.norm.bias"][None, :]),
    )
    spectral = linear(hidden, "acoustic_decoder.head.linear")
    bins = config.n_fft // 2 + 1
    magnitude = net.add_slice(spectral, (0, 0), (frames, bins), (1, 1)).get_output(0)
    phase = net.add_slice(spectral, (0, bins), (frames, bins), (1, 1)).get_output(0)
    magnitude = binary(
        unary(magnitude, trt.UnaryOperation.EXP),
        constant(np.full((1, 1), 100)),
        trt.ElementWiseOperation.MIN,
    )
    real, imaginary, window, envelope = istft_constants(frames, config)
    time = add(
        matmul(multiply(magnitude, unary(phase, trt.UnaryOperation.COS)), constant(real)),
        matmul(multiply(magnitude, unary(phase, trt.UnaryOperation.SIN)), constant(imaginary)),
    )
    time = reshape(multiply(time, constant(window[None, :])), (frames, 4, config.hop))
    # Four shifted streams express overlap-add without a quadratic scatter
    # matrix or a GPU helper kernel. TensorRT owns all execution lowering.
    streams = []
    for offset in range(4):
        chunk = net.add_slice(time, (0, offset, 0), (frames, 1, config.hop), (1, 1, 1)).get_output(
            0
        )
        parts = [reshape(chunk, (frames * config.hop,))]
        if offset:
            parts.insert(0, constant(np.zeros(offset * config.hop)))
        if offset < 3:
            parts.append(constant(np.zeros((3 - offset) * config.hop)))
        streams.append(concatenate(parts, 0))
    audio = add(add(streams[0], streams[1]), add(streams[2], streams[3]))
    audio = net.add_slice(
        audio, ((config.n_fft - config.hop) // 2,), (frames * config.hop,), (1,)
    ).get_output(0)
    audio = binary(audio, constant(envelope), trt.ElementWiseOperation.DIV)
    audio = reshape(audio, (1, frames * config.hop))
    audio.name = "waveform"
    net.mark_output(audio)
