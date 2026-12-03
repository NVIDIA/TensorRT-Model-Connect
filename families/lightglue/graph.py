# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import tensorrt as trt

from .config import CHANNELS, DESCRIPTOR_SIZE, HEADS, LAYERS

HEAD_SIZE = DESCRIPTOR_SIZE // HEADS


class Graph:
    def __init__(self, network, weights):
        self.net = network
        self.weights = weights
        self._constants = []

    def constant(self, values, dtype=np.float32):
        array = np.ascontiguousarray(values, dtype=dtype)
        # TensorRT borrows the buffers until engine serialization finishes.
        self._constants.append(array)
        return self.net.add_constant(array.shape, array).get_output(0)

    def shuffle(self, tensor, *, shape=None, transpose=None):
        layer = self.net.add_shuffle(tensor)
        if transpose is not None:
            layer.first_transpose = transpose
        if shape is not None:
            layer.reshape_dims = shape
        return layer.get_output(0)

    def elementwise(self, left, right, op):
        return self.net.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.elementwise(left, right, trt.ElementWiseOperation.SUM)

    def mul(self, left, right):
        return self.elementwise(left, right, trt.ElementWiseOperation.PROD)

    def unary(self, tensor, op):
        return self.net.add_unary(tensor, op).get_output(0)

    def gather(self, tensor, indices, axis):
        return self.net.add_gather(tensor, self.constant(indices, np.int32), axis).get_output(0)

    def matmul(self, left, right, *, transpose_right=False):
        right_op = trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(
            left, trt.MatrixOperation.NONE, right, right_op
        ).get_output(0)

    def activation(self, value, op):
        return self.net.add_activation(value, op).get_output(0)

    def softmax(self, value, axis):
        layer = self.net.add_softmax(value)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def linear(self, tensor, name, *, bias=True):
        weights = self.constant(self.weights[f"{name}.weight"])
        result = self.matmul(tensor, weights, transpose_right=True)
        if bias:
            result = self.add(result, self.constant(self.weights[f"{name}.bias"][None, :]))
        return result

    def conv(self, tensor, name):
        kernel = self.weights[f"{name}.weight"]
        layer = self.net.add_convolution_nd(
            tensor, kernel.shape[0], kernel.shape[2:], kernel, self.weights[f"{name}.bias"]
        )
        layer.padding_nd = (kernel.shape[2] // 2, kernel.shape[3] // 2)
        return layer.get_output(0)

    def output(self, tensor, name):
        tensor.name = name
        self.net.mark_output(tensor)


def detector(graph, config):
    height, width = config.height, config.width
    image = graph.net.add_input("image", trt.float32, (1, 1, height, width))
    features = image
    relu = trt.ActivationType.RELU
    prefix = "keypoint_detector"
    for index in range(len(CHANNELS)):
        block = f"{prefix}.encoder.conv_blocks.{index}"
        features = graph.activation(graph.conv(features, f"{block}.conv_a"), relu)
        features = graph.activation(graph.conv(features, f"{block}.conv_b"), relu)
        if index < len(CHANNELS) - 1:
            pool = graph.net.add_pooling_nd(features, trt.PoolingType.MAX, (2, 2))
            pool.stride_nd = (2, 2)
            features = pool.get_output(0)

    scores = graph.activation(graph.conv(features, f"{prefix}.keypoint_decoder.conv_score_a"), relu)
    scores = graph.softmax(graph.conv(scores, f"{prefix}.keypoint_decoder.conv_score_b"), 1)
    scores = graph.net.add_slice(
        scores, (0, 0, 0, 0), (1, 64, height // 8, width // 8), (1, 1, 1, 1)
    ).get_output(0)
    scores = graph.shuffle(scores, shape=(8, 8, height // 8, width // 8))
    scores = graph.shuffle(scores, shape=(1, 1, height, width), transpose=(2, 0, 3, 1))
    graph.output(_nonmaximum_suppression(graph, scores, height, width), "scores")

    descriptors = graph.activation(
        graph.conv(features, f"{prefix}.descriptor_decoder.conv_descriptor_a"), relu
    )
    descriptors = graph.conv(descriptors, f"{prefix}.descriptor_decoder.conv_descriptor_b")
    graph.output(graph.shuffle(descriptors, transpose=(0, 2, 3, 1)), "descriptors")


def _nonmaximum_suppression(graph, scores, height, width):
    def pool(value):
        layer = graph.net.add_pooling_nd(value, trt.PoolingType.MAX, (9, 9))
        layer.stride_nd = (1, 1)
        layer.padding_nd = (4, 4)
        return layer.get_output(0)

    zero = graph.constant(np.zeros((1, 1, 1, 1)))
    maximum = graph.elementwise(scores, pool(scores), trt.ElementWiseOperation.EQUAL)
    for _ in range(2):
        mask = graph.net.add_cast(maximum, trt.float32).get_output(0)
        suppress = graph.elementwise(pool(mask), zero, trt.ElementWiseOperation.GREATER)
        candidates = graph.net.add_select(suppress, zero, scores).get_output(0)
        new = graph.elementwise(candidates, pool(candidates), trt.ElementWiseOperation.EQUAL)
        unsuppressed = graph.unary(suppress, trt.UnaryOperation.NOT)
        new = graph.elementwise(new, unsuppressed, trt.ElementWiseOperation.AND)
        maximum = graph.elementwise(maximum, new, trt.ElementWiseOperation.OR)
    selected = graph.net.add_select(maximum, scores, zero).get_output(0)
    return graph.shuffle(selected, shape=(height, width))


def _rotary_features(graph, coordinates):
    phases = graph.linear(coordinates, "positional_encoder.projector", bias=False)
    phases = graph.gather(phases, np.arange(HEAD_SIZE) // 2, 1)
    phases = graph.shuffle(phases, shape=(1, -1, HEAD_SIZE))
    return tuple(graph.unary(phases, op) for op in (trt.UnaryOperation.COS, trt.UnaryOperation.SIN))


def _rotate(graph, tensor, rotary):
    cos, sin = rotary
    order = np.arange(HEAD_SIZE)
    swapped = graph.gather(tensor, order ^ 1, 2)
    sign = graph.constant(np.where(order % 2, 1, -1).reshape(1, 1, HEAD_SIZE))
    return graph.add(graph.mul(tensor, cos), graph.mul(graph.mul(swapped, sign), sin))


def _attention(graph, target, source, prefix, rotary=None):
    def projection(value, kind):
        projected = graph.linear(value, f"{prefix}.{kind}_proj")
        grouped = graph.shuffle(projected, shape=(-1, HEADS, HEAD_SIZE))
        return graph.shuffle(grouped, transpose=(1, 0, 2))

    query = projection(target, "q")
    key = projection(source, "k")
    value = projection(source, "v")
    if rotary is not None:
        query = _rotate(graph, query, rotary)
        key = _rotate(graph, key, rotary)
    query = graph.mul(query, graph.constant(np.full((1, 1, 1), HEAD_SIZE**-0.5)))
    probabilities = graph.softmax(graph.matmul(query, key, transpose_right=True), 2)
    attended = graph.matmul(probabilities, value)
    attended = graph.shuffle(attended, shape=(-1, DESCRIPTOR_SIZE), transpose=(1, 0, 2))
    return graph.linear(attended, f"{prefix}.o_proj")


def _attention_block(graph, target, source, prefix, rotary=None):
    message = _attention(graph, target, source, f"{prefix}_attention", rotary)
    concat = graph.net.add_concatenation([target, message])
    concat.axis = 1
    mlp = f"{prefix}_mlp"
    hidden = graph.linear(concat.get_output(0), f"{mlp}.fc1")
    scale = graph.constant(graph.weights[f"{mlp}.layer_norm.weight"][None, :])
    bias = graph.constant(graph.weights[f"{mlp}.layer_norm.bias"][None, :])
    norm = graph.net.add_normalization(hidden, scale, bias, 1 << 1)
    norm.epsilon = 1e-5
    hidden = graph.activation(norm.get_output(0), trt.ActivationType.GELU_ERF)
    return graph.add(target, graph.linear(hidden, f"{mlp}.fc2"))


def matching_layer(graph, index):
    inputs = []
    layer = f"transformer_layers.{index}"
    for side in ("first", "second"):
        descriptors = graph.net.add_input(f"{side}_descriptors", trt.float32, (-1, DESCRIPTOR_SIZE))
        coordinates = graph.net.add_input(f"{side}_coordinates", trt.float32, (-1, 2))
        descriptors.set_dimension_name(0, f"{side}_points")
        coordinates.set_dimension_name(0, f"{side}_points")
        rotary = _rotary_features(graph, coordinates)
        inputs.append(_attention_block(graph, descriptors, descriptors, f"{layer}.self", rotary))
    first, second = inputs
    outputs = (
        _attention_block(graph, first, second, f"{layer}.cross"),
        _attention_block(graph, second, first, f"{layer}.cross"),
    )
    assignment = f"match_assignment_layers.{index}"
    for side, descriptors in zip(("first", "second"), outputs, strict=True):
        graph.output(descriptors, f"{side}_updated")
        projected = graph.linear(descriptors, f"{assignment}.final_projection")
        graph.output(projected, f"{side}_projected")
        matchability = graph.linear(descriptors, f"{assignment}.matchability")
        graph.output(
            graph.activation(matchability, trt.ActivationType.SIGMOID), f"{side}_matchability"
        )
        if index < LAYERS - 1:
            token = graph.linear(descriptors, f"token_confidence.{index}.token")
            graph.output(graph.activation(token, trt.ActivationType.SIGMOID), f"{side}_confidence")


def assignment(graph):
    first = graph.net.add_input("first_projected", trt.float32, (-1, DESCRIPTOR_SIZE))
    second = graph.net.add_input("second_projected", trt.float32, (-1, DESCRIPTOR_SIZE))
    first_confidence = graph.net.add_input("first_matchability", trt.float32, (-1, 1))
    second_confidence = graph.net.add_input("second_matchability", trt.float32, (-1, 1))
    for tensor in (first, first_confidence):
        tensor.set_dimension_name(0, "first_points")
    for tensor in (second, second_confidence):
        tensor.set_dimension_name(0, "second_points")
    scale = graph.constant(np.full((1, 1), DESCRIPTOR_SIZE**-0.25))
    similarity = graph.matmul(
        graph.mul(first, scale), graph.mul(second, scale), transpose_right=True
    )
    column_confidence = graph.shuffle(second_confidence, transpose=(1, 0))
    score = graph.mul(graph.softmax(similarity, 0), graph.softmax(similarity, 1))
    score = graph.mul(graph.mul(score, first_confidence), column_confidence)
    graph.output(score, "match_scores")
