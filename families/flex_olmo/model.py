# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one strongly typed plan per decoder block (BF16 projections by default, or FP32)."""

from pathlib import Path

import numpy as np

from .checkpoint import Config, Weights, read_object, read_tokenizer


def bf16_bits(value):
    """Round FP32 values to the nearest bfloat16 (ties to even); return the raw 16-bit patterns."""
    bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def rotary_tables(length, dimension, theta):
    exponent = np.arange(0, dimension, 2, dtype=np.float32) / np.float32(dimension)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inverse = np.reciprocal(np.power(np.float64(theta), exponent).astype(np.float32))
        angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    if not np.isfinite(angles).all():
        raise ValueError("FlexOlmo rotary angles exceed the finite FP32 range")
    angles = np.concatenate((angles, angles), axis=1)
    return np.cos(angles), np.sin(angles)


class Decoder:
    """The projections run in ``precision``; the router, norms, residual, attention and cache in FP32."""

    def __init__(self, trt, network, config, weights, capacity, precision="fp32", quant=None):
        self.trt = trt
        self.network = network
        self.config = config
        self.weights = weights
        self.capacity = capacity
        self.narrow = {"fp32": None, "bf16": trt.bfloat16}[precision]
        self.quant = quant
        self.constants = []

    def constant(self, value, dtype=np.float32):
        array = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(array)
        return self.network.add_constant(array.shape, self.trt.Weights(array)).get_output(0)

    def bf16_constant(self, value):
        bits = bf16_bits(value)
        self.constants.append(bits)
        weights = self.trt.Weights(self.trt.bfloat16, bits.ctypes.data, bits.size)
        return self.network.add_constant(bits.shape, weights).get_output(0)

    def cast(self, tensor, dtype):
        return self.network.add_cast(tensor, dtype).get_output(0)

    def binary(self, left, right, operation):
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def sum(self, left, right):
        return self.binary(left, right, self.trt.ElementWiseOperation.SUM)

    def product(self, left, right):
        return self.binary(left, right, self.trt.ElementWiseOperation.PROD)

    def reshape(self, tensor, shape, permutation=None):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        if permutation is not None:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def matmul(self, left, right, transpose_right=False):
        operation = self.trt.MatrixOperation
        return self.network.add_matrix_multiply(
            left, operation.NONE, right, operation.TRANSPOSE if transpose_right else operation.NONE
        ).get_output(0)

    def dense(self, tensor, name):
        return self.matmul(tensor, self.constant(self.weights[name + ".weight"]), transpose_right=True)

    def linear(self, tensor, name):
        if self.quant is not None:
            quantized = self.quant.linear(self, tensor, name)
            if quantized is not None:
                return quantized
        if self.narrow is None:
            return self.dense(tensor, name)
        weight = self.bf16_constant(self.weights[name + ".weight"])
        product = self.matmul(self.cast(tensor, self.narrow), weight, transpose_right=True)
        return self.cast(product, self.trt.float32)

    def norm(self, tensor, name):
        squared = self.product(tensor, tensor)
        mean_square = self.network.add_reduce(
            squared, self.trt.ReduceOperation.AVG, 1 << 1, True
        ).get_output(0)
        variance = self.sum(mean_square, self.constant([[self.config.epsilon]]))
        root = self.network.add_unary(variance, self.trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(tensor, root, self.trt.ElementWiseOperation.DIV)
        return self.product(normalized, self.constant(self.weights[name + ".weight"][None, :]))

    def softmax(self, tensor, axis):
        layer = self.network.add_softmax(tensor)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def rotate(self, tensor, cosine, sine):
        heads, dim = self.config.heads, self.config.dim
        tensor = self.reshape(tensor, (heads, 1, dim))
        half_shape = (heads, 1, dim // 2)
        first = self.network.add_slice(tensor, (0, 0, 0), half_shape, (1, 1, 1)).get_output(0)
        second = self.network.add_slice(tensor, (0, 0, dim // 2), half_shape, (1, 1, 1)).get_output(0)
        negative = self.network.add_unary(second, self.trt.UnaryOperation.NEG).get_output(0)
        rotated = self.network.add_concatenation([negative, first])
        rotated.axis = 2
        return self.sum(self.product(tensor, cosine), self.product(rotated.get_output(0), sine))

    def experts(self, hidden, prefix):
        # Every expert is selected. Keep the reference accumulation order and
        # avoid materializing gathered copies of the bank for every token.
        probabilities = self.softmax(self.dense(hidden, prefix + ".gate"), 1)
        value = self.constant(np.zeros((1, self.config.width), dtype=np.float32))
        for expert in range(self.config.experts):
            name = prefix + f".experts.{expert}."
            gate = self.linear(hidden, name + "gate_proj")
            up = self.linear(hidden, name + "up_proj")
            sigmoid = self.network.add_activation(gate, self.trt.ActivationType.SIGMOID).get_output(0)
            gated = self.product(self.product(gate, sigmoid), up)
            output = self.linear(gated, name + "down_proj")
            probability = self.network.add_slice(
                probabilities, (0, expert), (1, 1), (1, 1)
            ).get_output(0)
            value = self.sum(value, self.product(probability, output))
        return value

    def output(self, name, tensor):
        tensor.name = name
        self.network.mark_output(tensor)

    def cache(self, name, current, insert):
        c = self.config
        past = self.network.add_input("past_" + name, self.trt.float32, (self.capacity, c.width))
        current = self.reshape(current, (1, c.width))
        present = self.network.add_select(insert, current, past).get_output(0)
        self.output("present_" + name, present)
        return self.reshape(present, (self.capacity, c.heads, c.dim), (1, 0, 2))

    def block(self, index, tables):
        c = self.config
        prefix = f"model.layers.{index}."
        hidden = self.network.add_input("hidden", self.trt.float32, (1, c.width))
        position = self.network.add_input("position", self.trt.int32, (1,))
        cosine, sine = (
            self.reshape(
                self.network.add_gather(self.constant(table), position, 0).get_output(0),
                (1, 1, c.dim),
            )
            for table in tables
        )
        compare = self.trt.ElementWiseOperation
        indices = self.constant(np.arange(self.capacity), np.int32)
        insert = self.reshape(self.binary(indices, position, compare.EQUAL), (self.capacity, 1))
        future = self.reshape(self.binary(indices, position, compare.GREATER), (1, 1, self.capacity))
        attention = prefix + "self_attn."
        query = self.norm(self.linear(hidden, attention + "q_proj"), attention + "q_norm")
        key = self.norm(self.linear(hidden, attention + "k_proj"), attention + "k_norm")
        value = self.linear(hidden, attention + "v_proj")
        query = self.rotate(query, cosine, sine)
        key_cache = self.cache("key", self.rotate(key, cosine, sine), insert)
        value_cache = self.cache("value", value, insert)
        logits = self.matmul(query, key_cache, transpose_right=True)
        scaled = self.product(logits, self.constant([[[c.dim ** -0.5]]]))
        masked = self.network.add_select(future, self.constant([[[-np.inf]]]), scaled).get_output(0)
        context = self.matmul(self.softmax(masked, 2), value_cache)
        projected = self.linear(self.reshape(context, (1, c.width)), attention + "o_proj")
        hidden = self.sum(hidden, self.norm(projected, prefix + "post_attention_layernorm"))
        mixture = self.experts(hidden, prefix + "mlp")
        hidden = self.sum(hidden, self.norm(mixture, prefix + "post_feedforward_layernorm"))
        self.output("next_hidden", hidden)

    def head(self):
        hidden = self.network.add_input("hidden", self.trt.float32, (1, self.config.width))
        self.output("logits", self.linear(self.norm(hidden, "model.norm"), "lm_head"))


def _build_plan(
    trt, writer, name, config, weights, capacity, verbose, block_index=None, *, tables=None, precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if quant is not None:
        quant.configure(options)
    graph = Decoder(trt, network, config, weights, capacity, precision, quant)
    if block_index is None:
        graph.head()
    else:
        graph.block(block_index, tables)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"FlexOlmo TensorRT build failed for {name}")
    with writer.open_section(name) as section:
        section.write(memoryview(plan))


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("flex_olmo does not support dynamic_kv_cache")
    if (request.task, request.backend) != ("text_continuation", "trt") or request.precision not in ("fp32", "bf16"):
        raise ValueError("FlexOlmo requires text_continuation with BF16 or FP32 TensorRT")
    for field, value, supported in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
    ):
        if value != supported:
            raise ValueError(f"FlexOlmo does not support {field}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"FlexOlmo quantization must be none or fp8, not {quantization!r}")
    if quantization != "none" and request.precision != "bf16":
        raise ValueError("FlexOlmo FP8 quantization requires precision bf16")

    root = Path(request.model_dir)
    metadata = read_object(root / "config.json")
    if "quantization_config" in metadata:
        raise ValueError("FlexOlmo builds from the original FP32 checkpoint; this checkpoint is already quantized")
    config = Config.from_metadata(metadata)
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = min(256, config.max_positions)
    if type(capacity) is not int or not 2 <= capacity <= config.max_positions:
        raise ValueError("FlexOlmo sequence capacity is outside checkpoint positions")
    tables = rotary_tables(capacity, config.dim, config.theta)
    tokenizer = read_tokenizer(root / "tokenizer.json", config)

    import tensorrt as trt

    with Weights(root, config) as weights:
        quant = None
        if quantization != "none":
            from .quantization import decoder_quantization

            quant = decoder_quantization(config, weights["model.norm.weight"], quantization)
        writer.set_header(family="flex_olmo", task=request.task, backend=request.backend)
        writer.add_bytes("tokenizer.json", tokenizer)
        embedding = weights["model.embed_tokens.weight"]
        with writer.open_section("embeddings.f32") as section:
            section.write(memoryview(embedding.astype("<f4", copy=False)))
        del embedding
        for index in range(config.layers):
            _build_plan(
                trt, writer, f"block_{index}.plan", config, weights, capacity, request.verbose, index,
                tables=tables, precision=request.precision, quant=quant,
            )
        _build_plan(trt, writer, "head.plan", config, weights, capacity, request.verbose, precision=request.precision)
        writer.add_json(
            "runtime.json",
            {
                "schema_version": 1,
                "width": config.width,
                "vocab_size": config.vocab,
                "num_layers": config.layers,
                "max_sequence_length": capacity,
                "bos_token_id": config.bos,
                "eos_token_id": config.eos,
            },
        )
