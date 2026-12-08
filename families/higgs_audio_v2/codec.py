# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private DAC codebook reconstruction and waveform decoder."""

import math
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, config, debug):
        self.n, self.w, self.c, self.debug = network, weights, config, debug
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"HiggsAudioV2 DAC checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"HiggsAudioV2 DAC checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def binary(self, a, b, op):
        if not isinstance(b, trt.ITensor):
            b = self.constant(np.full((1,) * len(a.shape), b, np.float32))
        return self.n.add_elementwise(a, b, op).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.DIV)

    def reshape(self, value, shape, transpose=None):
        layer = self.n.add_shuffle(value)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def output(self, value, name):
        value = self.n.add_identity(value).get_output(0)
        value.name = name
        self.n.mark_output(value)

    def cat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def conv(self, x, name, stride=1, padding=0, dilation=1, deconv=False):
        w = self.weight(name + ".weight")
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(
            x,
            w.shape[1] if deconv else w.shape[0],
            (w.shape[-1], 1),
            trt.Weights(w[..., None]),
            trt.Weights(self.weight(name + ".bias")),
        )
        layer.stride_nd = (stride, 1)
        layer.padding_nd = (padding, 0)
        if deconv:
            layer.pre_padding = (padding, 0)
            layer.post_padding = (padding - stride % 2, 0)
        else:
            layer.dilation_nd = (dilation, 1)
        return layer.get_output(0)

    def snake(self, x, name):
        alpha = self.constant(self.weight(name + ".alpha")[..., None])
        sine = self.n.add_unary(self.mul(x, alpha), trt.UnaryOperation.SIN).get_output(0)
        reciprocal = self.n.add_unary(self.add(alpha, 1e-9), trt.UnaryOperation.RECIP).get_output(0)
        return self.add(x, self.mul(reciprocal, self.mul(sine, sine)))

    def residual(self, x, name, dilation):
        y = self.conv(
            self.snake(x, name + ".snake1"),
            name + ".conv1",
            padding=3 * dilation,
            dilation=dilation,
        )
        y = self.conv(self.snake(y, name + ".snake2"), name + ".conv2")
        return self.add(x, y)

    def block(self, x, name, stride, decoder):
        if decoder:
            x = self.conv(
                self.snake(x, name + ".snake1"),
                name + ".conv_t1",
                stride,
                math.ceil(stride / 2),
                deconv=True,
            )
        for i, dilation in enumerate((1, 3, 9), 1):
            x = self.residual(x, name + f".res_unit{i}", dilation)
        if not decoder:
            x = self.conv(
                self.snake(x, name + ".snake1"), name + ".conv1", stride, math.ceil(stride / 2)
            )
        return x

    def linear(self, x, name):
        weight = self.constant(self.weight(name + ".weight")[None])
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return self.add(y, self.constant(self.weight(name + ".bias")[None, None]))

    def decode(self):
        codes = self.n.add_input("audio_codes", trt.int32, (1, self.c["num_codebooks"], -1))
        quantized = None
        for i in range(self.c["num_codebooks"]):
            p = f"quantizer.quantizers.{i}"
            indices = self.n.add_gather(codes, self.constant([i], np.int32), 1).get_output(0)
            table = self.constant(self.weight(p + ".codebook.embed"))
            vectors = self.n.add_gather(table, indices, 0).get_output(0)
            vectors = self.reshape(vectors, (1, -1, self.c["codebook_dim"]))
            vectors = self.linear(vectors, p + ".project_out")
            quantized = vectors if quantized is None else self.add(quantized, vectors)
        if self.debug:
            self.output(quantized, "quantized")
        x = self.linear(quantized, "fc2")
        x = self.reshape(x, (1, -1, self.c["hidden_size"]), (0, 2, 1))
        x = self.reshape(x, (1, self.c["hidden_size"], -1, 1))
        x = self.conv(x, "acoustic_decoder.conv1", padding=3)
        for i, stride in enumerate(self.c["upsampling_ratios"]):
            x = self.block(x, f"acoustic_decoder.block.{i}", stride, True)
            if self.debug:
                self.output(self.reshape(x, (1, x.shape[1], -1)), f"decoder_{i}")
        x = self.conv(self.snake(x, "acoustic_decoder.snake1"), "acoustic_decoder.conv2", padding=3)
        self.output(self.reshape(x, (1, -1)), "audio_values")
