# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native FP32 TensorRT graph for Autoformer's univariate Student-t mean."""

import math

import numpy as np
import tensorrt as trt

from .graph_constants import correlation_indices, moving_average_weights


class AutoformerGraph:
    def __init__(self, network, config, weights):
        self.network = network
        self.config = config
        self.weights = weights
        self.constants = []
        self.context = config["context_length"]
        self.horizon = config["prediction_length"]
        self.label = config["label_length"]
        self.history = self.context + max(config["lags_sequence"])

    def constant(self, value):
        array = np.ascontiguousarray(value)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def zeros(self, shape):
        return self.constant(np.zeros(shape, dtype=np.float32))

    def reshape(self, tensor, shape):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def gather(self, tensor, indices, axis=0):
        return self.network.add_gather(tensor, indices, axis).get_output(0)

    def rows(self, tensor, start, stop):
        return self.gather(tensor, self.constant(np.arange(start, stop, dtype=np.int32)))

    def concat(self, tensors, axis):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def matmul(self, a, b, transpose_b=False):
        op = trt.MatrixOperation
        return self.network.add_matrix_multiply(
            a, op.NONE, b, op.TRANSPOSE if transpose_b else op.NONE
        ).get_output(0)

    def add(self, a, b):
        return self.network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def subtract(self, a, b):
        return self.network.add_elementwise(a, b, trt.ElementWiseOperation.SUB).get_output(0)

    def multiply(self, a, b):
        return self.network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def mean(self, tensor, axis, keep_dims):
        return self.network.add_reduce(
            tensor, trt.ReduceOperation.AVG, 1 << axis, keep_dims
        ).get_output(0)

    def linear(self, tensor, name):
        output = self.matmul(
            tensor, self.constant(self.weights[f"{name}.weight"]), transpose_b=True
        )
        bias = self.weights.get(f"{name}.bias")
        return self.add(output, self.constant(bias[None, :])) if bias is not None else output

    def norm(self, tensor, name, seasonal=False):
        prefix = f"{name}.layernorm" if seasonal else name
        scale = self.constant(self.weights[f"{prefix}.weight"][None, :])
        bias = self.constant(self.weights[f"{prefix}.bias"][None, :])
        layer = self.network.add_normalization(tensor, scale, bias, 1 << 1)
        layer.epsilon = 1e-5
        result = layer.get_output(0)
        return self.subtract(result, self.mean(result, 0, True)) if seasonal else result

    def decompose(self, tensor):
        average = moving_average_weights(tensor.shape[0], self.config["moving_average"])
        trend = self.matmul(self.constant(average), tensor)
        return self.subtract(tensor, trend), trend

    def attention(self, query, source, name):
        q = self.linear(query, f"{name}.q_proj")
        k = self.linear(source, f"{name}.k_proj")
        v = self.linear(source, f"{name}.v_proj")
        length, width = q.shape
        if source.shape[0] < length:
            # The Transformers cross-attention branch truncates the query before
            # applying its length-n FFT, which implicitly zero-pads the prefix.
            fill = length - source.shape[0]
            q = self.concat([self.rows(q, 0, fill), self.zeros((length - fill, width))], 0)
            k = self.concat([k, self.zeros((fill, width))], 0)
            v = self.concat([v, self.zeros((fill, width))], 0)
        elif source.shape[0] > length:
            k, v = self.rows(k, 0, length), self.rows(v, 0, length)

        # Dot products sum over heads and head channels before the circular
        # time reduction. This is the mean FFT correlation in the time domain.
        pairs = self.reshape(self.matmul(q, k, transpose_b=True), (length * length,))
        diagonal = self.gather(pairs, self.constant(correlation_indices(length)))
        corr = self.mean(diagonal, 1, False)
        corr = self.multiply(corr, self.constant(np.array([length / width], dtype=np.float32)))

        count = int(self.config["autocorrelation_factor"] * math.log(length))
        top = self.network.add_topk(
            self.reshape(corr, (1, length)), trt.TopKOperation.MAX, count, 2
        )
        softmax = self.network.add_softmax(top.get_output(0))
        softmax.axes = 1 << 1
        offsets = self.reshape(top.get_output(1), (count, 1))
        positions = self.constant(np.arange(length, dtype=np.int32)[None, :])
        doubled = self.concat([v, v], 0)
        shifted = self.gather(doubled, self.add(offsets, positions))
        weighted = self.multiply(shifted, self.reshape(softmax.get_output(0), (count, 1, 1)))
        summed = self.network.add_reduce(weighted, trt.ReduceOperation.SUM, 1, False).get_output(0)
        return self.linear(summed, f"{name}.out_proj")

    def feed_forward(self, tensor, name):
        hidden = self.linear(tensor, f"{name}.fc1")
        hidden = self.network.add_activation(hidden, trt.ActivationType.GELU_ERF).get_output(0)
        return self.add(tensor, self.linear(hidden, f"{name}.fc2"))

    def embed(self, tensor, name, start):
        values = self.linear(tensor, f"{name}.value_embedding.value_projection")
        positions = self.weights[f"{name}.embed_positions.weight"][start : start + tensor.shape[0]]
        return self.norm(self.add(values, self.constant(positions)), f"{name}.layernorm_embedding")

    def encode(self, lags, features):
        prefix = "model.encoder"
        history = self.concat([lags, self.rows(features, 0, self.context)], 1)
        x = self.embed(history, prefix, 0)
        for i in range(self.config["encoder_layers"]):
            name = f"{prefix}.layers.{i}"
            x = self.add(x, self.attention(x, x, f"{name}.self_attn"))
            x = self.norm(x, f"{name}.self_attn_layer_norm")
            x, _ = self.decompose(x)
            x, _ = self.decompose(self.feed_forward(x, name))
            x = self.norm(x, f"{name}.final_layer_norm", seasonal=True)
        return x

    def project_trend(self, trend, name):
        weights = self.weights[f"{name}.trend_projection.weight"]
        time = np.arange(trend.shape[0], dtype=np.int32)
        projected = []
        for tap in range(3):
            rows = self.gather(trend, self.constant((time + tap - 1) % time.size))
            projected.append(self.matmul(rows, self.constant(weights[:, :, tap]), transpose_b=True))
        return self.add(self.add(projected[0], projected[1]), projected[2])

    def decode(self, lags, features, encoded):
        prefix = "model.decoder"
        start = self.context - self.label
        seasonal, history_trend = self.decompose(lags)
        future_zero = self.zeros((self.horizon, lags.shape[1]))
        future_mean = self.gather(
            self.mean(lags, 0, True), self.constant(np.zeros(self.horizon, dtype=np.int32))
        )
        tail_features = self.rows(features, start, self.context + self.horizon)
        seasonal = self.concat([self.rows(seasonal, start, self.context), future_zero], 0)
        trend = self.concat([self.rows(history_trend, start, self.context), future_mean], 0)
        trend = self.concat([trend, tail_features], 1)
        x = self.embed(self.concat([seasonal, tail_features], 1), prefix, start)
        for i in range(self.config["decoder_layers"]):
            name = f"{prefix}.layers.{i}"
            x, first = self.decompose(self.add(x, self.attention(x, x, f"{name}.self_attn")))
            x = self.norm(x, f"{name}.self_attn_layer_norm")
            x, second = self.decompose(
                self.add(x, self.attention(x, encoded, f"{name}.encoder_attn"))
            )
            x = self.norm(x, f"{name}.encoder_attn_layer_norm")
            x, third = self.decompose(self.feed_forward(x, name))
            x = self.norm(x, f"{name}.final_layer_norm", seasonal=True)
            trend = self.add(
                trend, self.project_trend(self.add(self.add(first, second), third), name)
            )
        combined = self.add(self.linear(x, f"{prefix}.seasonality_projection"), trend)
        return self.rows(combined, self.label, self.label + self.horizon)

    def populate(self):
        values = self.network.add_input("normalized_history", trt.float32, (self.history,))
        length = self.context + self.horizon
        calendar = self.network.add_input("calendar", trt.float32, (length, 2))
        log_scale = self.network.add_input("log_scale", trt.float32, (1, 1))
        series = self.network.add_input("series_id", trt.int32, (1,))
        embedding = self.gather(
            self.constant(self.weights["model.embedder.embedders.0.weight"]), series
        )
        static = self.concat([embedding, self.zeros((1, 1)), log_scale], 1)
        static = self.gather(static, self.constant(np.zeros(length, dtype=np.int32)))
        features = self.concat([static, calendar], 1)
        times = np.arange(self.history - self.context, self.history, dtype=np.int32)[:, None]
        lag_indices = times - np.asarray(self.config["lags_sequence"], dtype=np.int32)
        lags = self.gather(values, self.constant(lag_indices))
        decoded = self.decode(lags, features, self.encode(lags, features))
        # StudentTOutput's second projection is its location and mean.
        result = self.linear(decoded, "parameter_projection.proj.1")
        result.name = "point_forecast"
        self.network.mark_output(result)
