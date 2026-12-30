# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private DAC frontend and bidirectional audio encoder."""

import numpy as np
import tensorrt as trt

from .graph import NUMPY_TYPES


class AudioGraph:
    """The DAC frontend and the convolutional patch embedder always run in FP32 (with
    FP16 or TF32 inputs they change the features of a pure tone by about 20%); the
    transformer runs in ``dtype``."""

    def __init__(
        self, network, config, weights, samples=96000, debug=False, dtype=trt.float32, quant=None
    ):
        self.n, self.c, self.w, self.samples, self.debug = network, config, weights, samples, debug
        self.quant = quant
        self.a = config["audio_config"]
        self.storage = []
        self.dtype = dtype
        # Type of new floating constants: FP32 until the frontend is done.
        self.work = trt.float32

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"pe_audio_video missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"pe_audio_video nonfinite checkpoint tensor {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32, like=None):
        value = np.ascontiguousarray(value, dtype=dtype)
        if value.dtype == np.float32:
            value = np.ascontiguousarray(
                value.astype(NUMPY_TYPES[self.work if like is None else like])
            )
        self.storage.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y, np.float32), like=x.dtype)
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def output(self, x, name):
        x = self.n.add_identity(self.cast(x, trt.float32)).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def emit(self, x, name):
        if self.debug:
            self.output(x, name)
        return x

    def conv(self, x, name, stride=1, dilation=1, pad=0):
        w = self.weight(name + ".weight")
        b = self.weight(name + ".bias")
        layer = self.n.add_convolution_nd(
            x, w.shape[0], (w.shape[-1], 1), trt.Weights(w[..., None]), trt.Weights(b)
        )
        layer.stride_nd = (stride, 1)
        layer.dilation_nd = (dilation, 1)
        layer.padding_nd = (pad, 0)
        return layer.get_output(0)

    def snake(self, x, name):
        alpha = self.constant(self.weight(name + ".alpha")[..., None])
        sine = self.n.add_unary(self.mul(x, alpha), trt.UnaryOperation.SIN).get_output(0)
        reciprocal = self.n.add_unary(self.add(alpha, 1e-9), trt.UnaryOperation.RECIP).get_output(0)
        return self.add(x, self.mul(reciprocal, self.mul(sine, sine)))

    def silu(self, x):
        return self.mul(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def linear(self, x, name):
        rank = len(x.shape)
        y = self.quant.matmul(self.n, x, name) if self.quant is not None else None
        if y is None:
            w = self.weight(name + ".weight")
            rhs = self.constant(w.T.reshape((1,) * (rank - 2) + w.T.shape), like=x.dtype)
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
            ).get_output(0)
        if name + ".bias" in self.w:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (rank - 1) + (-1,)), like=y.dtype
                ),
            )
        return y

    def rms(self, x, name):
        # FP32 statistics: the FP16 residual stream reaches about 1600, its square overflows.
        dtype = x.dtype
        x = self.cast(x, trt.float32)
        square = self.mul(x, x)
        rank = len(x.shape)
        mean = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << (rank - 1), True).get_output(
            0
        )
        inv = self.n.add_unary(
            self.add(mean, self.a["rms_norm_eps"]), trt.UnaryOperation.SQRT
        ).get_output(0)
        x = self.cast(self.binary(x, inv, trt.ElementWiseOperation.DIV), dtype)
        return self.mul(
            x,
            self.constant(
                self.weight(name + ".weight").reshape((1,) * (rank - 1) + (-1,)), like=dtype
            ),
        )

    def groupnorm(self, x, name):
        axes = (1 << 1) | (1 << 2) | (1 << 3)
        mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = self.sub(x, mean)
        var = self.n.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axes, True
        ).get_output(0)
        deviation = self.n.add_unary(self.add(var, 1e-5), trt.UnaryOperation.SQRT).get_output(0)
        norm = self.binary(centered, deviation, trt.ElementWiseOperation.DIV)
        return self.add(
            self.mul(norm, self.constant(self.weight(name + ".weight").reshape(1, -1, 1, 1))),
            self.constant(self.weight(name + ".bias").reshape(1, -1, 1, 1)),
        )

    def frontend(self, x):
        p = "audio_encoder.embedder.dac_encoder"
        x = self.conv(x, p + ".conv1", pad=3)
        for i, stride in enumerate(self.a["dac_config"]["downsampling_ratios"]):
            b = p + f".block.{i}"
            for j, dilation in enumerate((1, 3, 9), 1):
                u = b + f".res_unit{j}"
                y = self.conv(
                    self.snake(x, u + ".snake1"), u + ".conv1", dilation=dilation, pad=3 * dilation
                )
                y = self.conv(self.snake(y, u + ".snake2"), u + ".conv2")
                x = self.add(x, y)
            x = self.conv(
                self.snake(x, b + ".snake1"), b + ".conv1", stride=stride, pad=(stride + 1) // 2
            )
            self.emit(x, f"dac_{i}")
        x = self.conv(self.snake(x, p + ".snake1"), p + ".conv2", pad=1)
        x = self.conv(x, "audio_encoder.embedder.bottleneck")
        channels, frames = x.shape[1:3]
        x = self.reshape(x, (1, channels, frames), (0, 2, 1))
        x = self.linear(x, "audio_encoder.embedder.data_proj")
        self.emit(x, "embedded")
        cls = self.constant(self.weight("audio_encoder.patch_embedder.class_embedding"))
        concat = self.n.add_concatenation([cls, x])
        concat.axis = 1
        x = concat.get_output(0)
        x = self.reshape(x, (1, frames + 1, self.a["hidden_size"], 1), (0, 2, 1, 3))
        residual = x
        for i in (1, 2):
            b = f"audio_encoder.patch_embedder.resnet_block.block{i}"
            x = self.conv(self.silu(self.groupnorm(x, b + ".groupnorm")), b + ".project", pad=1)
        x = self.add(x, residual)
        x = self.emit(self.reshape(x, (1, self.a["hidden_size"], frames + 1), (0, 2, 1)), "patches")
        self.work = self.dtype
        return self.cast(x, self.dtype)

    def rotary(self, x):
        batch, heads, frames, dim = x.shape
        base = self.a["rope_parameters"]["rope_theta"]
        inverse = 1 / np.power(
            np.float32(base), np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
        )
        angles = np.arange(frames, dtype=np.float32)[:, None] * inverse[None]
        cos = self.constant(np.cos(angles)[None, None, ..., None])
        sin = self.constant(np.sin(angles)[None, None, ..., None])
        pairs = self.reshape(x, (batch, heads, frames, dim // 2, 2))
        evens = self.n.add_slice(
            pairs, (0, 0, 0, 0, 0), (batch, heads, frames, dim // 2, 1), (1, 1, 1, 1, 1)
        ).get_output(0)
        odds = self.n.add_slice(
            pairs, (0, 0, 0, 0, 1), (batch, heads, frames, dim // 2, 1), (1, 1, 1, 1, 1)
        ).get_output(0)
        first = self.sub(self.mul(evens, cos), self.mul(odds, sin))
        second = self.add(self.mul(evens, sin), self.mul(odds, cos))
        concat = self.n.add_concatenation([first, second])
        concat.axis = 4
        return self.reshape(concat.get_output(0), (batch, heads, frames, dim))

    def attention(self, x, name):
        heads, kv, dim = (
            self.a["num_attention_heads"],
            self.a["num_key_value_heads"],
            self.a["head_dim"],
        )
        frames = x.shape[1]
        values = []
        for part, h in (("q", heads), ("k", kv), ("v", kv)):
            t = self.reshape(self.linear(x, name + "." + part + "_proj"), (1, frames, h, dim))
            if part != "v":
                t = self.rms(t, name + "." + part + "_norm")
            t = self.reshape(t, (1, frames, h, dim), (0, 2, 1, 3))
            if part != "v":
                t = self.rotary(t)
            if h != heads:
                indices = self.constant(
                    np.repeat(np.arange(kv, dtype=np.int32), heads // kv), np.int32
                )
                t = self.n.add_gather(t, indices, 1).get_output(0)
            values.append(t)
        q, k, v = values
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probs = self.n.add_softmax(self.mul(scores, dim**-0.5))
        probs.axes = 1 << 3
        context = self.n.add_matrix_multiply(
            probs.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (1, frames, heads * dim)
        return self.linear(merged.get_output(0), name + ".o_proj")

    def build(self):
        x = self.n.add_input("input_values", trt.float32, (1, 1, self.samples, 1))
        x = self.frontend(x)
        for i in range(self.a["num_hidden_layers"]):
            p = f"audio_encoder.layers.{i}"
            x = self.add(x, self.attention(self.rms(x, p + ".input_layernorm"), p + ".self_attn"))
            y = self.rms(x, p + ".post_attention_layernorm")
            y = self.mul(
                self.silu(self.linear(y, p + ".mlp.gate_proj")), self.linear(y, p + ".mlp.up_proj")
            )
            x = self.emit(self.add(x, self.linear(y, p + ".mlp.down_proj")), f"layer_{i}")
        x = self.linear(self.rms(x, "audio_encoder.norm"), "audio_encoder.output")
        pooled = self.n.add_slice(x, (0, 0, 0), (1, 1, x.shape[2]), (1, 1, 1)).get_output(0)
        self.emit(pooled, "audio_pool")
        x = self.n.add_slice(x, (0, 1, 0), (1, x.shape[1] - 1, x.shape[2]), (1, 1, 1)).get_output(0)
        self.output(x, "audio_hidden")
