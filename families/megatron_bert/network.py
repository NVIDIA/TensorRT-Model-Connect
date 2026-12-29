# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for the pre-LayerNorm Megatron-BERT encoder.

In fp16 (the default) the weights, embeddings, residual stream, attention and GEMMs are
float16; every layer norm takes its statistics in float32 and the final layer norm writes
the float32 features, so the engine inputs and outputs are the same for both precisions.
fp32 builds the previous engine with TF32 off. With FP8 (``quantization.py``) the
quantized projections read FP8 weights and a quantized fp16 input.
"""

import math

import numpy as np
import tensorrt as trt

from .model import EncoderConfig

PRECISIONS = ("fp16", "fp32")


class EncoderGraph:
    """Construct the family graph and validate each consumed weight."""

    def __init__(
        self,
        network,
        config: EncoderConfig,
        weights: dict,
        sequence_length: int,
        *,
        precision: str = "fp32",
        quant=None,
    ):
        if precision not in PRECISIONS:
            raise ValueError(f"Megatron-BERT builds {PRECISIONS}, got {precision!r}")
        self.network = network
        self.config = config
        self.weights = weights
        self.sequence_length = sequence_length
        self.np_type = np.float16 if precision == "fp16" else np.float32
        self.trt_type = trt.float16 if precision == "fp16" else trt.float32
        self.quant = quant
        # TensorRT keeps constant pointers alive until serialization completes.
        self.constants = []

    def constant(self, values, dtype=None):
        """Keep a contiguous backing array (network precision by default) for a constant."""
        data = np.ascontiguousarray(values, dtype=self.np_type if dtype is None else dtype)
        self.constants.append(data)
        return self.network.add_constant(data.shape, data).get_output(0)

    def cast(self, tensor, dtype):
        """Cast a tensor unless it already has the requested type."""
        return (
            tensor if tensor.dtype == dtype else self.network.add_cast(tensor, dtype).get_output(0)
        )

    def weight(self, name, shape, *, reshape=None, dtype=None):
        """Read a finite checkpoint float tensor of the expected shape."""
        weight = self.weights[name]
        if tuple(weight.shape) != shape or not weight.is_floating_point():
            raise ValueError(f"Invalid Megatron-BERT tensor {name}: expected float shape {shape}")
        data = weight.detach().float().numpy()
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite Megatron-BERT tensor: {name}")
        return self.constant(data if reshape is None else data.reshape(reshape), dtype)

    def op(self, operation, a, b):
        """Return the only output of a binary elementwise operation."""
        return self.network.add_elementwise(a, b, operation).get_output(0)

    def add(self, a, b):
        """Add activations, residuals or biases of the same type."""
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

    def quantized_input(self, tensor, names):
        """The FP8 Quantize/Dequantize of an input shared by ``names``, or None."""
        if self.quant is None:
            return None
        modules = [name.removeprefix("encoder.") for name in names]
        return self.quant.quantize_input(self.network, tensor, modules)

    def affine(self, tensor, name, output_width, *, quantized=None):
        """Apply HF Linear weights stored in output-by-input order.

        ``quantized`` is the FP8 Quantize/Dequantize of ``tensor``; a projection with FP8
        weights uses it, the others read ``tensor``.
        """
        input_width = tensor.shape[-1]
        bias = self.weight(f"{name}.bias", (output_width,), reshape=(1, output_width))
        module = name.removeprefix("encoder.")
        if quantized is not None and module in self.quant.scales:
            product = self.quant.matmul(self.network, quantized, module)
        else:
            weight = self.weight(f"{name}.weight", (output_width, input_width))
            product = self.matmul(tensor, weight, transpose_rhs=True)
        return self.add(product, bias)

    def norm(self, tensor, name, *, output_type=None):
        """Normalize in FP32, including the variance and the checkpoint epsilon.

        The result returns to the network type unless ``output_type`` is given.
        """
        shape = (self.config.hidden,)
        gamma = self.weight(f"{name}.weight", shape, reshape=(1, *shape), dtype=np.float32)
        beta = self.weight(f"{name}.bias", shape, reshape=(1, *shape), dtype=np.float32)
        layer = self.network.add_normalization_v2(
            self.cast(tensor, trt.float32), gamma, beta, 1 << 1
        )
        layer.epsilon = self.config.epsilon
        return self.cast(layer.get_output(0), self.trt_type if output_type is None else output_type)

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
        """Calculate bidirectional masked attention (FP32 scores in the fp32 build)."""
        heads = self.config.heads
        width = self.config.hidden // heads
        shape = (self.sequence_length, heads, width)
        names = [f"{name}.self.{kind}" for kind in ("query", "key", "value")]
        quantized = self.quantized_input(tensor, names)
        query, key, value = (
            self.reshape(
                self.affine(tensor, projection, self.config.hidden, quantized=quantized),
                shape,
                post=(1, 0, 2),
            )
            for projection in names
        )
        scores = self.matmul(query, key, transpose_rhs=True)
        scores = self.op(
            trt.ElementWiseOperation.PROD, scores, self.constant([[[1 / math.sqrt(width)]]])
        )
        softmax = self.network.add_softmax(self.add(scores, mask))
        softmax.axes = 1 << 2
        context = self.matmul(softmax.get_output(0), value)
        rows = self.reshape(context, (self.sequence_length, self.config.hidden), pre=(1, 0, 2))
        output = f"{name}.output.dense"
        return self.affine(
            rows, output, self.config.hidden, quantized=self.quantized_input(rows, [output])
        )

    def layer(self, hidden, index, mask):
        """Apply one attention and feed-forward block with pre-normalization."""
        name = f"encoder.layer.{index}"
        normalized = self.norm(hidden, f"{name}.attention.ln")
        hidden = self.add(hidden, self.attention(normalized, f"{name}.attention", mask))
        normalized = self.norm(hidden, f"{name}.ln")
        fc1, fc2 = f"{name}.intermediate.dense", f"{name}.output.dense"
        activation = self.gelu(
            self.affine(
                normalized,
                fc1,
                self.config.intermediate,
                quantized=self.quantized_input(normalized, [fc1]),
            )
        )
        output = self.affine(
            activation, fc2, self.config.hidden, quantized=self.quantized_input(activation, [fc2])
        )
        return self.add(hidden, output)

    def populate(self):
        """Build the static single-sequence encoder."""
        ids = self.network.add_input("input_ids", trt.int32, (self.sequence_length,))
        mask = self.network.add_input("attention_mask", trt.float32, (1, 1, self.sequence_length))
        # The runtime marks padding with the lowest float; it becomes -inf in fp16.
        mask = self.cast(mask, self.trt_type)
        hidden = self.embeddings(ids)
        for index in range(self.config.layers):
            hidden = self.layer(hidden, index, mask)
        features = self.norm(hidden, "encoder.ln", output_type=trt.float32)
        features.name = "last_hidden_state"
        self.network.mark_output(features)


def build_plan(
    config: EncoderConfig,
    weights: dict,
    sequence_length: int,
    *,
    verbose: bool,
    precision: str = "fp16",
    quant=None,
) -> bytes:
    """Build the encoder plan in fp16 (optionally FP8) or in FP32 with TF32 off."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
    if quant is not None:
        # Level 3 makes the FP8 engine 10% to 13% faster than level 1 on B200 and B300;
        # the fp16 engine keeps level 1, which is faster on B300 (see README).
        options.builder_optimization_level = 3
        # Keep per-layer tactic names so the FP8 lowering can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = EncoderGraph(
        network, config, weights, sequence_length, precision=precision, quant=quant
    )
    graph.populate()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the Megatron-BERT encoder")
    return bytes(plan)
