# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for the pre-LayerNorm Megatron-BERT encoder."""

import math

import numpy as np
import tensorrt as trt

from .model import EncoderConfig


class EncoderGraph:
    """Construct the family graph and validate each consumed weight."""

    def __init__(self, network, config: EncoderConfig, weights: dict, sequence_length: int):
        self.network = network
        self.config = config
        self.weights = weights
        self.sequence_length = sequence_length
        # TensorRT keeps constant pointers alive until serialization completes.
        self.constants = []

    def constant(self, values):
        """Keep a contiguous FP32 backing array for a network constant."""
        data = np.ascontiguousarray(values, dtype=np.float32)
        self.constants.append(data)
        return self.network.add_constant(data.shape, data).get_output(0)

    def weight(self, name, shape, *, reshape=None):
        """Read a finite checkpoint float tensor of the expected shape."""
        weight = self.weights[name]
        if tuple(weight.shape) != shape or not weight.is_floating_point():
            raise ValueError(f"Invalid Megatron-BERT tensor {name}: expected float shape {shape}")
        data = weight.detach().float().numpy()
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite Megatron-BERT tensor: {name}")
        return self.constant(data if reshape is None else data.reshape(reshape))

    def op(self, operation, a, b):
        """Return the only output of a binary elementwise operation."""
        return self.network.add_elementwise(a, b, operation).get_output(0)

    def add(self, a, b):
        """Add FP32 activations, residuals or biases."""
        return self.op(trt.ElementWiseOperation.SUM, a, b)

    def matmul(self, a, b, *, transpose_rhs=False):
        """Apply a matrix multiplication across the leading dimensions."""
        rhs_op = trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(a, trt.MatrixOperation.NONE, b, rhs_op).get_output(
            0
        )

    def reshape(self, tensor, shape, *, pre=None, post=None):
        """Reshape a tensor with the head-axis transpose at the requested side."""
        layer = self.network.add_shuffle(tensor)
        if pre is not None:
            layer.first_transpose = pre
        layer.reshape_dims = shape
        if post is not None:
            layer.second_transpose = post
        return layer.get_output(0)

    def affine(self, tensor, name, output_width):
        """Apply HF Linear weights stored in output-by-input order."""
        input_width = tensor.shape[-1]
        weight = self.weight(f"{name}.weight", (output_width, input_width))
        bias = self.weight(f"{name}.bias", (output_width,), reshape=(1, output_width))
        return self.add(self.matmul(tensor, weight, transpose_rhs=True), bias)

    def norm(self, tensor, name):
        """Normalize in FP32, including the variance and the checkpoint epsilon."""
        shape = (self.config.hidden,)
        gamma = self.weight(f"{name}.weight", shape, reshape=(1, *shape))
        beta = self.weight(f"{name}.bias", shape, reshape=(1, *shape))
        layer = self.network.add_normalization_v2(tensor, gamma, beta, 1 << 1)
        layer.epsilon = self.config.epsilon
        return layer.get_output(0)

    def gelu(self, tensor):
        """Use the erf GELU in the upstream config."""
        multiply = trt.ElementWiseOperation.PROD
        scaled = self.op(multiply, tensor, self.constant([[1 / math.sqrt(2)]]))
        erf = self.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        half = self.op(multiply, tensor, self.constant([[0.5]]))
        return self.op(multiply, half, self.add(erf, self.constant([[1.0]])))

    def embeddings(self, ids):
        """Add token embeddings, type-zero embeddings, and absolute positions."""
        hidden = self.config.hidden
        word = self.weight("embeddings.word_embeddings.weight", (self.config.vocab, hidden))
        types = self.weight(
            "embeddings.token_type_embeddings.weight", (self.config.type_vocab, hidden)
        )
        pos = self.weight("embeddings.position_embeddings.weight", (self.config.positions, hidden))
        tokens = self.network.add_gather(word, ids, 0).get_output(0)
        first_type = self.network.add_slice(types, (0, 0), (1, hidden), (1, 1)).get_output(0)
        positions = self.network.add_slice(
            pos, (0, 0), (self.sequence_length, hidden), (1, 1)
        ).get_output(0)
        return self.add(self.add(tokens, first_type), positions)

    def attention(self, tensor, name, mask):
        """Calculate bidirectional masked attention with FP32 scores and accumulations."""
        heads = self.config.heads
        width = self.config.hidden // heads
        shape = (self.sequence_length, heads, width)
        query, key, value = (
            self.reshape(
                self.affine(tensor, f"{name}.self.{kind}", self.config.hidden),
                shape,
                post=(1, 0, 2),
            )
            for kind in ("query", "key", "value")
        )
        scores = self.matmul(query, key, transpose_rhs=True)
        scores = self.op(
            trt.ElementWiseOperation.PROD, scores, self.constant([[[1 / math.sqrt(width)]]])
        )
        softmax = self.network.add_softmax(self.add(scores, mask))
        softmax.axes = 1 << 2
        context = self.matmul(softmax.get_output(0), value)
        rows = self.reshape(context, (self.sequence_length, self.config.hidden), pre=(1, 0, 2))
        return self.affine(rows, f"{name}.output.dense", self.config.hidden)

    def layer(self, hidden, index, mask):
        """Apply one attention and feed-forward block with pre-normalization."""
        name = f"encoder.layer.{index}"
        normalized = self.norm(hidden, f"{name}.attention.ln")
        hidden = self.add(hidden, self.attention(normalized, f"{name}.attention", mask))
        normalized = self.norm(hidden, f"{name}.ln")
        activation = self.gelu(
            self.affine(normalized, f"{name}.intermediate.dense", self.config.intermediate)
        )
        return self.add(hidden, self.affine(activation, f"{name}.output.dense", self.config.hidden))

    def populate(self):
        """Build the static single-sequence encoder."""
        ids = self.network.add_input("input_ids", trt.int32, (self.sequence_length,))
        mask = self.network.add_input("attention_mask", trt.float32, (1, 1, self.sequence_length))
        hidden = self.embeddings(ids)
        for index in range(self.config.layers):
            hidden = self.layer(hidden, index, mask)
        features = self.norm(hidden, "encoder.ln")
        features.name = "last_hidden_state"
        self.network.mark_output(features)


def build_plan(
    config: EncoderConfig, weights: dict, sequence_length: int, *, verbose: bool
) -> bytes:
    """Build the encoder plan using TensorRT's FP32 tactics."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
    graph = EncoderGraph(network, config, weights, sequence_length)
    graph.populate()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the Megatron-BERT encoder")
    return bytes(plan)
