# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Inworld AI

import math

import numpy as np
import tensorrt as trt

from .config import band_edges


class Graph:
    """Offline voice isolation network.

    ``precision`` sets the type of the band encoders, attention and feed-forward layers,
    the Mamba input, convolution and step projections and decoder heads (``fp32`` or
    ``fp16``). Layer-norm statistics, the exclusive self-attention projection, the selective
    scan, the Mamba output projections and the engine input and output stay float32 in
    both precisions. ``quant`` (``quantization.Fp8Projections``) runs the Mamba ``in_proj``
    and ``out_proj`` projections it lists in FP8.
    """

    def __init__(self, network, weights, config, frames, precision="fp32", quant=None):
        self.n, self.w, self.c, self.frames = network, weights, config, frames
        self.quant = quant
        self.storage, self.used = [], set()
        self.work = trt.float16 if precision == "fp16" else trt.float32

    @staticmethod
    def numpy_type(x):
        return np.float16 if x.dtype == trt.float16 else np.float32

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def constant(self, value, dtype=np.float32):
        value = np.asarray(value, dtype=dtype)
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValueError("voice_isolator nonfinite graph constant")
        if not value.flags.c_contiguous:
            value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def weight(self, key, shape=None):
        if key not in self.w:
            raise ValueError(f"voice_isolator missing checkpoint tensor {key}")
        value = np.asarray(self.w[key], dtype=np.float32)
        if (shape is not None and value.shape != shape) or not np.isfinite(value).all():
            raise ValueError(f"voice_isolator invalid checkpoint tensor {key}: {value.shape}")
        self.used.add(key)
        return value

    def binary(self, a, b, kind):
        if not isinstance(b, trt.ITensor):
            b = self.constant(np.full((1,) * len(a.shape), b, np.float32), self.numpy_type(a))
        return self.n.add_elementwise(a, b, kind).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def reshape(self, x, shape):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = order
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, start, size, (1,) * len(size)).get_output(0)

    def concat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def activate(self, x, kind):
        layer = self.n.add_activation(x, kind)
        if kind == trt.ActivationType.SOFTPLUS:
            layer.alpha, layer.beta = 1.0, 1.0
        return layer.get_output(0)

    def silu(self, x):
        return self.mul(x, self.activate(x, trt.ActivationType.SIGMOID))

    def linear(self, x, key, out_width, bias=True):
        value = self.weight(key + ".weight", (out_width, x.shape[-1]))
        if self.quant is not None and key in self.quant:
            if bias:
                raise ValueError(f"voice_isolator FP8 projection {key} has no bias")
            return self.quant.linear(self.n, x, key)
        dtype = self.numpy_type(x)
        w = self.constant(value.reshape((1,) * (len(x.shape) - 2) + value.shape), dtype)
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias:
            b = self.weight(key + ".bias", (out_width,))
            y = self.add(
                y, self.constant(b.reshape((1,) * (len(x.shape) - 1) + (out_width,)), dtype)
            )
        return y

    def norm(self, x, key):
        width = x.shape[-1]
        shape = (1,) * (len(x.shape) - 1) + (width,)
        # Float32 statistics, scale and bias; the result in the type of x.
        work, x = x.dtype, self.cast(x, trt.float32)
        scale = self.constant(self.weight(key + ".weight", (width,)).reshape(shape))
        bias = self.constant(self.weight(key + ".bias", (width,)).reshape(shape))
        layer = self.n.add_normalization_v2(x, scale, bias, 1 << (len(x.shape) - 1))
        layer.epsilon = 1e-5
        return self.cast(layer.get_output(0), work)

    def reduce(self, x, kind, axis, keep=True):
        return self.n.add_reduce(x, kind, 1 << axis, keep).get_output(0)

    def rope(self, x):
        batch, heads, length, dim = x.shape
        half = dim // 2
        angles = np.outer(
            np.arange(length, dtype=np.float32),
            10000.0 ** (-np.arange(half, dtype=np.float32) / half),
        )
        cos = self.constant(np.cos(angles)[None, None], self.numpy_type(x))
        sin = self.constant(np.sin(angles)[None, None], self.numpy_type(x))
        a = self.slice(x, (0, 0, 0, 0), (batch, heads, length, half))
        b = self.slice(x, (0, 0, 0, half), (batch, heads, length, half))
        return self.concat(
            [
                self.sub(self.mul(a, cos), self.mul(b, sin)),
                self.add(self.mul(a, sin), self.mul(b, cos)),
            ],
            3,
        )

    def attention(self, x, key, time):
        batch, length, width = x.shape
        heads, dim = self.c["num_heads"], width // self.c["num_heads"]
        if time:
            projected = self.linear(x, key + ".qkv", 3 * width)
        else:
            dtype = self.numpy_type(x)
            w = self.constant(self.weight(key + ".in_proj_weight", (3 * width, width))[None], dtype)
            projected = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            projected = self.add(
                projected,
                self.constant(self.weight(key + ".in_proj_bias", (3 * width,))[None, None], dtype),
            )
        chunks = [
            self.transpose(
                self.reshape(
                    self.slice(projected, (0, 0, i * width), (batch, length, width)),
                    (batch, length, heads, dim),
                ),
                (0, 2, 1, 3),
            )
            for i in range(3)
        ]
        query, keys, values = chunks
        if time:
            query, keys = self.rope(query), self.rope(keys)
        scores = self.n.add_matrix_multiply(
            self.mul(query, dim**-0.5),
            trt.MatrixOperation.NONE,
            keys,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        probabilities = self.n.add_softmax(scores)
        probabilities.axes = 1 << 3
        output = self.n.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, values, trt.MatrixOperation.NONE
        ).get_output(0)
        if self.c["exclusive_self_attention"] and self.c["exclusive_axes"] in (
            "both",
            "time" if time else "band",
        ):
            # The projection off the value direction stays float32.
            work, output, values = (
                output.dtype,
                *(self.cast(v, trt.float32) for v in (output, values)),
            )
            dot = self.reduce(self.mul(output, values), trt.ReduceOperation.SUM, 3)
            norm = self.binary(
                self.reduce(self.mul(values, values), trt.ReduceOperation.SUM, 3),
                1e-6,
                trt.ElementWiseOperation.MAX,
            )
            coefficient = self.binary(dot, norm, trt.ElementWiseOperation.DIV)
            output = self.cast(self.sub(output, self.mul(coefficient, values)), work)
        output = self.reshape(self.transpose(output, (0, 2, 1, 3)), (batch, length, width))
        return self.linear(output, key + (".proj" if time else ".out_proj"), width)

    def transformer(self, x, key, time):
        width = self.c["width"]
        x = self.add(
            x,
            self.attention(
                self.norm(x, key + ".norm1"), key + (".attn" if time else ".self_attn"), time
            ),
        )
        y = self.linear(
            self.norm(x, key + ".norm2"), key + (".ffn.0" if time else ".linear1"), 4 * width
        )
        y = self.activate(y, trt.ActivationType.GELU_ERF)
        return self.add(x, self.linear(y, key + (".ffn.3" if time else ".linear2"), width))

    def scan(self, u, delta, b, c, key):
        """Selective scan in float32; the result in float32."""
        batch, frames, inner = u.shape
        states = self.c["mamba_state"]
        loop = self.n.add_loop()
        count = self.constant(np.array(frames, dtype=np.int32), np.int32)
        loop.add_trip_limit(count, trt.TripLimit.COUNT)
        # Each step casts its own slice to float32 (a cast before the iterators fails to compile).
        inputs = [
            self.cast(loop.add_iterator(value, 1).get_output(0), trt.float32)
            for value in (u, delta, b, c)
        ]
        ut, dt, bt, ct = inputs
        zero = self.n.add_fill((batch, inner, states), trt.FillOperation.LINSPACE, trt.float32)
        zero.set_input(1, self.constant(np.array(0, dtype=np.float32)))
        zero.set_input(2, self.constant(np.zeros(3, dtype=np.float32)))
        carried = loop.add_recurrence(zero.get_output(0))
        a = self.constant((-np.exp(self.weight(key + ".A_log", (inner, states))))[None])
        decay = self.n.add_unary(
            self.mul(self.reshape(dt, (batch, inner, 1)), a), trt.UnaryOperation.EXP
        ).get_output(0)
        drive = self.mul(
            self.reshape(self.mul(dt, ut), (batch, inner, 1)), self.reshape(bt, (batch, 1, states))
        )
        state = self.add(self.mul(decay, carried.get_output(0)), drive)
        carried.set_input(1, state)
        y = self.reduce(
            self.mul(state, self.reshape(ct, (batch, 1, states))), trt.ReduceOperation.SUM, 2, False
        )
        collected = loop.add_loop_output(y, trt.LoopOutput.CONCATENATE, 1)
        collected.set_input(1, count)
        return collected.get_output(0)

    def mamba(self, x, key):
        """Projections up to the scan in the type of ``x``; the gated scan output, the output
        projection and the result in float32 (they exceed the float16 range)."""
        batch, frames, width = x.shape
        inner = self.c["mamba_expand"] * width
        states, rank = self.c["mamba_state"], math.ceil(width / 16)
        xz = self.linear(x, key + ".in_proj", 2 * inner, False)
        u = self.slice(xz, (0, 0, 0), (batch, frames, inner))
        z = self.slice(xz, (0, 0, inner), (batch, frames, inner))
        columns = self.reshape(self.transpose(u, (0, 2, 1)), (batch, inner, frames, 1))
        kernel = self.c["mamba_conv"]
        dtype = self.numpy_type(x)
        weight = self.weight(key + ".conv1d.weight", (inner, 1, kernel)).astype(dtype)
        bias = self.weight(key + ".conv1d.bias", (inner,)).astype(dtype)
        self.storage.extend([weight, bias])
        conv = self.n.add_convolution_nd(
            columns, inner, (kernel, 1), trt.Weights(weight[..., None]), trt.Weights(bias)
        )
        conv.num_groups = inner
        conv.pre_padding, conv.post_padding = (kernel - 1, 0), (0, 0)
        u = self.silu(
            self.transpose(self.reshape(conv.get_output(0), (batch, inner, frames)), (0, 2, 1))
        )
        projected = self.linear(u, key + ".x_proj", rank + 2 * states, False)
        dt = self.slice(projected, (0, 0, 0), (batch, frames, rank))
        b = self.slice(projected, (0, 0, rank), (batch, frames, states))
        c = self.slice(projected, (0, 0, rank + states), (batch, frames, states))
        delta = self.activate(self.linear(dt, key + ".dt_proj", inner), trt.ActivationType.SOFTPLUS)
        y = self.scan(u, delta, b, c, key)
        u, z = self.cast(u, trt.float32), self.cast(z, trt.float32)
        skip = self.constant(self.weight(key + ".D", (inner,))[None, None])
        y = self.mul(self.add(y, self.mul(u, skip)), self.silu(z))
        return self.linear(y, key + ".out_proj", width, False)

    def reverse(self, x):
        indices = self.constant(np.arange(x.shape[1] - 1, -1, -1, dtype=np.int32), np.int32)
        return self.n.add_gather(x, indices, 1).get_output(0)

    def bidirectional(self, x, key):
        # The Mamba outputs exceed the float16 range; their sum with x, the output projection
        # and the layer-norm statistics stay float32, only the normalized result returns to
        # the type of x.
        wide = self.cast(x, trt.float32)
        forward = self.add(self.mamba(x, key + ".forward_blocks"), wide)
        backward = self.add(
            self.reverse(self.mamba(self.reverse(x), key + ".backward_blocks")), wide
        )
        joined = self.concat([forward, backward], 2)
        projected = self.linear(joined, key + ".output_proj", self.c["width"])
        return self.add(x, self.cast(self.norm(projected, key + ".norm"), x.dtype))

    def network(self):
        edges, frames, width = band_edges(self.c), self.frames, self.c["width"]
        bands, bins = len(edges), self.c["n_fft"] // 2 + 1
        spectrum = self.n.add_input("spectrum", trt.float32, (1, bins, frames, 2))
        encoded = []
        for i, (start, end) in enumerate(edges):
            part = self.slice(spectrum, (0, start, 0, 0), (1, end - start, frames, 2))
            part = self.reshape(self.transpose(part, (0, 2, 1, 3)), (1, frames, 2 * (end - start)))
            part = self.cast(part, self.work)
            part = self.linear(self.norm(part, f"encoders.{i}.0"), f"encoders.{i}.1", width)
            encoded.append(self.reshape(part, (1, 1, frames, width)))
        features = self.concat(encoded, 1)
        features = self.add(
            features,
            self.constant(
                self.weight("band_embedding", (bands, width))[None, :, None],
                self.numpy_type(features),
            ),
        )
        for i, kind in enumerate(self.c["block_types"]):
            key = f"blocks.{i}"
            time = self.reshape(features, (bands, frames, width))
            time = (
                self.transformer(time, key + ".time_transformer", True)
                if kind == "transformer"
                else self.bidirectional(time, key + ".time_mamba")
            )
            frequency = self.reshape(
                self.transpose(self.reshape(time, (1, bands, frames, width)), (0, 2, 1, 3)),
                (frames, bands, width),
            )
            frequency = (
                self.transformer(frequency, key + ".band_transformer", False)
                if kind == "transformer"
                else self.bidirectional(frequency, key + ".freq_mamba")
            )
            features = self.transpose(
                self.reshape(frequency, (1, frames, bands, width)), (0, 2, 1, 3)
            )
        condition = self.weight("denoise_decoder.condition.weight", (2 * width, 2))[
            :, 0
        ] + self.weight("denoise_decoder.condition.bias", (2 * width,))
        dtype = self.numpy_type(features)
        features = self.add(
            self.mul(features, self.constant((1 + condition[:width])[None, None, None], dtype)),
            self.constant(condition[width:][None, None, None], dtype),
        )
        outputs = []
        for i, (start, end) in enumerate(edges):
            value = self.reshape(
                self.slice(features, (0, i, 0, 0), (1, 1, frames, width)), (1, frames, width)
            )
            key = f"denoise_decoder.heads.{i}"
            value = self.activate(
                self.linear(self.norm(value, key + ".0"), key + ".1", width),
                trt.ActivationType.GELU_ERF,
            )
            value = self.linear(value, key + ".3", 4 * (end - start))
            outputs.append(self.reshape(value, (1, frames, end - start, 4)))
        raw = self.cast(self.transpose(self.concat(outputs, 2), (0, 2, 1, 3)), trt.float32)
        raw.name = "raw"
        self.n.mark_output(raw)
        unused = set(self.w) - self.used
        if unused:
            raise ValueError(f"voice_isolator unused checkpoint tensors: {sorted(unused)}")


def compile_engine(weights, config, frames=801, verbose=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights, config, frames, precision, quant)
    graph.network()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("voice_isolator TensorRT graph build failed")
    return bytes(plan)
