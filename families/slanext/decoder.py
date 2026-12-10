# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One FP32 attention and GRU step of the SLANeXt structure head."""

import tensorrt as trt

from .config import ATTENTION_CELL, FEATURE_COUNT, GENERATOR, HIDDEN_SIZE, VOCAB_SIZE
from .graph import build_engine


def _gru(graph, value, previous):
    prefix = ATTENTION_CELL + ".rnn."
    projected = []
    for operand, suffix in ((value, "ih"), (previous, "hh")):
        weights = graph.weight(prefix + "weight_" + suffix)
        bias = graph.reshape(graph.weight(prefix + "bias_" + suffix), (1, 3 * HIDDEN_SIZE))
        result = graph.add(graph.matmul(operand, weights, transpose_right=True), bias)
        projected.append(
            [
                graph.net.add_slice(
                    result, (0, index * HIDDEN_SIZE), (1, HIDDEN_SIZE), (1, 1)
                ).get_output(0)
                for index in range(3)
            ]
        )

    (input_reset, input_update, input_new), (hidden_reset, hidden_update, hidden_new) = projected
    sigmoid = trt.ActivationType.SIGMOID
    multiply = trt.ElementWiseOperation.PROD
    reset = graph.net.add_activation(graph.add(input_reset, hidden_reset), sigmoid).get_output(0)
    update = graph.net.add_activation(graph.add(input_update, hidden_update), sigmoid).get_output(0)
    candidate = graph.add(input_new, graph.op(reset, hidden_new, multiply))
    candidate = graph.net.add_activation(candidate, trt.ActivationType.TANH).get_output(0)
    difference = graph.op(previous, candidate, trt.ElementWiseOperation.SUB)
    return graph.add(candidate, graph.op(update, difference, multiply))


def _define_step(graph):
    features = graph.net.add_input("image_features", trt.float32, (FEATURE_COUNT, HIDDEN_SIZE))
    projected = graph.net.add_input("attention_features", trt.float32, (FEATURE_COUNT, HIDDEN_SIZE))
    previous = graph.net.add_input("previous_hidden", trt.float32, (1, HIDDEN_SIZE))
    onehot = graph.net.add_input("previous_token", trt.float32, (1, VOCAB_SIZE))
    history = graph.linear(previous, ATTENTION_CELL + ".hidden_to_hidden", bias=True)
    hidden = graph.add(projected, history)
    hidden = graph.net.add_activation(hidden, trt.ActivationType.TANH).get_output(0)
    scores = graph.linear(hidden, ATTENTION_CELL + ".score")
    softmax = graph.net.add_softmax(graph.transpose(scores, (1, 0)))
    softmax.axes = 1 << 1
    context = graph.matmul(softmax.get_output(0), features)
    joined = graph.net.add_concatenation([context, onehot])
    joined.axis = 1
    state = _gru(graph, joined.get_output(0), previous)
    logits = graph.linear(state, GENERATOR + ".fc1", bias=True)
    graph.mark(graph.linear(logits, GENERATOR + ".fc2", bias=True), "logits")
    graph.mark(state, "next_hidden")


def build_decoder(weights, *, verbose):
    return build_engine(weights, _define_step, verbose=verbose)
