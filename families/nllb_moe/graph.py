# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT stages for the NLLB-MoE encoder and decoder.

FP32 builds run every layer in FP32. fp16 builds keep the residual stream,
layer norms, router, softmax and expert mixing in FP32 and run the projection
and expert matrix multiplies with fp16 weights.
"""

import math

import numpy as np
import tensorrt as trt


_EXPERT_GROUP_SIZE = 8


_COMPUTE_TYPES = {
    "fp32": (trt.float32, np.float32),
    "fp16": (trt.float16, np.float16),
}


class Graph:
    def __init__(self, network, config, stack, weights, precision="fp32"):
        self.network = network
        self.config = config
        self.stack = stack
        self.weights = weights
        self.buffers = []
        self.compute_type, self.compute_numpy = _COMPUTE_TYPES[precision]

    def constant(self, value):
        value = np.ascontiguousarray(value)
        self.buffers.append(value)
        return self.network.add_constant(value.shape, value).get_output(0)

    def scalar(self, value, rank, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def shape(self, x, dimensions, *, before=None, after=None):
        shuffle = self.network.add_shuffle(x)
        if before is not None:
            shuffle.first_transpose = before
        shuffle.reshape_dims = dimensions
        if after is not None:
            shuffle.second_transpose = after
        return shuffle.get_output(0)

    def ew(self, lhs, rhs, op):
        return self.network.add_elementwise(lhs, rhs, op).get_output(0)

    def add(self, lhs, rhs):
        return self.ew(lhs, rhs, trt.ElementWiseOperation.SUM)

    def mul(self, lhs, rhs):
        return self.ew(lhs, rhs, trt.ElementWiseOperation.PROD)

    def reduce(self, x, axis, op, *, keep=True):
        return self.network.add_reduce(x, op, 1 << axis, keep).get_output(0)

    def select(self, condition, yes, no):
        return self.network.add_select(condition, yes, no).get_output(0)

    def matmul(self, a, b, *, transpose=False):
        return self.network.add_matrix_multiply(
            a,
            trt.MatrixOperation.NONE,
            b,
            trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE,
        ).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.network.add_cast(x, dtype).get_output(0)

    def compute(self, x):
        return self.cast(x, self.compute_type)

    def fp32_weight(self, name, shape):
        return self.weights.get(name, shape)

    def compute_weight(self, name, shape):
        weight = self.fp32_weight(name, shape)
        if self.compute_numpy is np.float32:
            return weight
        converted = weight.astype(self.compute_numpy)
        if not np.isfinite(converted).all():
            raise ValueError(f"NLLB-MoE weight {name} overflows {np.dtype(self.compute_numpy)}")
        return converted

    def linear(self, x, name, incoming, outgoing, *, bias=True):
        """Project a compute-type input with compute-type weights."""
        weight = self.compute_weight(f"{name}.weight", (outgoing, incoming))
        y = self.matmul(x, self.constant(weight[None]), transpose=True)
        if bias:
            shift = self.compute_weight(f"{name}.bias", (outgoing,))
            y = self.add(y, self.constant(shift.reshape(1, 1, outgoing)))
        return y

    def norm(self, x, name):
        width = self.config.width
        scale = self.fp32_weight(f"{name}.weight", (width,))
        shift = self.fp32_weight(f"{name}.bias", (width,))
        layer = self.network.add_normalization(
            x,
            self.constant(scale.reshape(1, 1, width)),
            self.constant(shift.reshape(1, 1, width)),
            1 << 2,
        )
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def attention(self, x, memory, mask, name):
        """Attend from compute-type inputs; return the FP32 residual update."""
        width = self.config.width
        heads = self.stack.attention_heads
        head_width = width // heads

        def projection(value, kind):
            projected = self.linear(value, f"{name}.{kind}_proj", width, width)
            return self.shape(projected, (0, 0, heads, head_width), after=(0, 2, 1, 3))

        q = projection(x, "q")
        k = projection(memory, "k")
        v = projection(memory, "v")
        # Scores, the mask and the softmax stay FP32: the mask uses the FP32
        # lowest value, which has no 16-bit representation.
        scores = self.cast(self.matmul(q, k, transpose=True), trt.float32)
        scores = self.mul(scores, self.scalar(head_width**-0.5, 4))
        zero = self.scalar(0, 4)
        legal = self.ew(mask, zero, trt.ElementWiseOperation.EQUAL)
        scores = self.select(legal, scores, mask)
        probabilities = self.network.add_softmax(scores)
        probabilities.axes = 1 << 3
        # A fully masked row has no keys to normalize over.
        weights = self.select(legal, probabilities.get_output(0), zero)
        combined = self.matmul(self.compute(weights), v)
        hidden = self.shape(combined, (0, 0, width), before=(0, 2, 1, 3))
        return self.cast(self.linear(hidden, f"{name}.out_proj", width, width), trt.float32)

    def router(self, x, name, valid):
        experts = self.config.num_experts
        # The router stays FP32 in every build, like the checkpoint's router_dtype.
        weight = self.fp32_weight(f"{name}.router.classifier.weight", (experts, self.config.width))
        logits = self.matmul(x, self.constant(weight[None]), transpose=True)
        ids = self.constant(np.arange(experts, dtype=np.int32).reshape(1, 1, experts))
        sentinel = self.scalar(experts, 3, np.int32)

        def one_hot_argmax(value):
            largest = self.reduce(value, 2, trt.ReduceOperation.MAX)
            tied = self.ew(value, largest, trt.ElementWiseOperation.EQUAL)
            winner = self.reduce(self.select(tied, ids, sentinel), 2, trt.ReduceOperation.MIN)
            return self.ew(ids, winner, trt.ElementWiseOperation.EQUAL)

        softmax = self.network.add_softmax(logits)
        softmax.axes = 1 << 2
        probabilities = softmax.get_output(0)
        first = one_hot_argmax(probabilities)
        second = one_hot_argmax(self.select(first, self.scalar(-np.inf, 3), logits))
        active = self.ew(first, second, trt.ElementWiseOperation.OR)
        if self.config.mask_expert_padding:
            active = self.ew(active, valid, trt.ElementWiseOperation.AND)
        gates = self.select(active, probabilities, self.scalar(0, 3))
        denominator = self.reduce(gates, 2, trt.ReduceOperation.SUM)
        denominator = self.ew(
            denominator, self.scalar(np.finfo(np.float32).eps, 3), trt.ElementWiseOperation.MAX
        )
        return self.ew(gates, denominator, trt.ElementWiseOperation.DIV)

    def expert_group(self, x, gates, name, members):
        """Run one expert group on compute-type ``x``; mix the outputs in FP32."""
        width = self.config.width
        inner = self.stack.ffn_width

        def weights(suffix, shape):
            return self.constant(
                np.stack(
                    [
                        self.compute_weight(f"{name}.experts.expert_{i}.{suffix}", shape)
                        for i in members
                    ]
                )
            )

        up = self.matmul(x, weights("fc1.weight", (inner, width)), transpose=True)
        up = self.add(up, self.shape(weights("fc1.bias", (inner,)), (len(members), 1, inner)))
        activated = self.network.add_activation(up, trt.ActivationType.RELU).get_output(0)
        down = self.matmul(activated, weights("fc2.weight", (width, inner)), transpose=True)
        down = self.add(down, self.shape(weights("fc2.bias", (width,)), (len(members), 1, width)))
        down = self.cast(down, trt.float32)
        indices = self.constant(np.asarray(members, dtype=np.int32))
        group_gates = self.network.add_gather(gates, indices, 2).get_output(0)
        group_gates = self.shape(group_gates, (len(members), 0, 1), before=(2, 1, 0))
        # Suppress unselected outputs before multiplying so an overflow in an
        # unrouted expert cannot turn a zero contribution into NaN.
        zero = self.scalar(0, 3)
        routed = self.ew(group_gates, zero, trt.ElementWiseOperation.GREATER)
        selected = self.select(routed, down, zero)
        return self.reduce(self.mul(selected, group_gates), 0, trt.ReduceOperation.SUM)

    def ffn(self, x, name, layer_index, valid):
        """Feed-forward block on the FP32 normalized input; returns an FP32 update."""
        width = self.config.width
        inner = self.stack.ffn_width
        hidden = self.compute(x)
        if layer_index not in self.stack.sparse_layers:
            y = self.linear(hidden, f"{name}.fc1", width, inner)
            y = self.network.add_activation(y, trt.ActivationType.RELU).get_output(0)
            return self.cast(self.linear(y, f"{name}.fc2", inner, width), trt.float32)
        # With capacity equal to sequence length, each expert can receive all
        # tokens. Top-one and top-two are distinct, so no assignment is dropped.
        # The router reads the FP32 input, so routing matches the FP32 model.
        gates = self.router(x, name, valid)
        groups = range(0, self.config.num_experts, _EXPERT_GROUP_SIZE)
        result = None
        for start in groups:
            members = range(start, min(start + _EXPERT_GROUP_SIZE, self.config.num_experts))
            contribution = self.expert_group(hidden, gates, name, members)
            result = contribution if result is None else self.add(result, contribution)
        return self.mul(result, self.scalar(self.config.expert_scale, 3))

    def embedding(self, ids, positions, name):
        width = self.config.width
        token_name = f"{name}.embed_tokens.weight"
        if token_name not in self.weights.mapping:
            token_name = "shared.weight"
        weight = self.compute_weight(token_name, (self.config.vocab_size, width))
        tokens = self.network.add_gather(self.constant(weight), ids, 0).get_output(0)
        tokens = self.cast(tokens, trt.float32)
        if self.config.scale_embedding:
            tokens = self.mul(tokens, self.scalar(math.sqrt(width), 3))
        half = width // 2
        frequencies = np.exp(np.arange(half, dtype=np.float32) * (-math.log(10000) / (half - 1)))
        position_count = self.config.pad_id + self.config.max_sequence_length + 1
        angles = np.arange(position_count, dtype=np.float32)[:, None] * frequencies
        sinusoidal = np.concatenate((np.sin(angles), np.cos(angles)), axis=1)
        if width % 2:
            sinusoidal = np.pad(sinusoidal, ((0, 0), (0, 1)))
        sinusoidal[self.config.pad_id, :] = 0
        position_features = self.network.add_gather(
            self.constant(sinusoidal), positions, 0
        ).get_output(0)
        return self.add(tokens, position_features)


def build_stage(config, name, start, end, weights, *, precision="fp32", verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    profile = builder.create_optimization_profile()
    maximum = config.max_sequence_length
    optimum = min(32, maximum)

    def input_tensor(name, dtype, shape):
        tensor = network.add_input(name, dtype, shape)
        shapes = [
            tuple(length if x == -1 else x for x in shape) for length in (1, optimum, maximum)
        ]
        profile.set_shape(name, *shapes)
        return tensor

    stack = getattr(config, name)
    graph = Graph(network, config, stack, weights, precision)
    if start == 0:
        ids = input_tensor("token_ids", trt.int32, (1, -1))
        positions = input_tensor("position_ids", trt.int32, (1, -1))
        hidden = graph.embedding(ids, positions, name)
    else:
        hidden = input_tensor("hidden", trt.float32, (1, -1, config.width))

    mask_shape = (1, 1, -1, -1) if name == "decoder" else (1, 1, 1, -1)
    mask = input_tensor("attention_mask", trt.float32, mask_shape)
    needs_router_mask = config.mask_expert_padding and any(
        start <= layer < end for layer in stack.sparse_layers
    )
    valid = None
    if needs_router_mask:
        valid_ids = input_tensor("valid", trt.int32, (1, -1, 1))
        valid = network.add_cast(valid_ids, trt.bool).get_output(0)
    if name == "decoder":
        memory = graph.compute(input_tensor("encoder_hidden", trt.float32, (1, -1, config.width)))
        cross_mask = input_tensor("cross_mask", trt.float32, (1, 1, 1, -1))
    for layer in range(start, end):
        prefix = f"{name}.layers.{layer}"
        normalized = graph.compute(graph.norm(hidden, f"{prefix}.self_attn_layer_norm"))
        self_attention = graph.attention(normalized, normalized, mask, f"{prefix}.self_attn")
        hidden = graph.add(hidden, self_attention)
        if name == "decoder":
            normalized = graph.compute(graph.norm(hidden, f"{prefix}.cross_attention_layer_norm"))
            cross_attention = graph.attention(
                normalized, memory, cross_mask, f"{prefix}.cross_attention"
            )
            hidden = graph.add(hidden, cross_attention)
        normalized = graph.norm(hidden, f"{prefix}.ff_layer_norm")
        hidden = graph.add(hidden, graph.ffn(normalized, f"{prefix}.ffn", layer, valid))
    if end == stack.depth:
        hidden = graph.norm(hidden, f"{name}.layer_norm")
    hidden.name = "hidden_output"
    network.mark_output(hidden)
    settings.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError(f"NLLB-MoE TensorRT failed to build {name} layers {start}:{end}")
    return plan
