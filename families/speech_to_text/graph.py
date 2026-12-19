# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import tensorrt as trt

from .config import ENCODER_FRAMES, MAX_FRAMES, MEL_BINS, positions


class Graph:
    def __init__(self, network, config, weights, capacity, quant_ctx=None):
        self.net = network
        self.quant_ctx = quant_ctx
        self.config = config
        self.weights = list(weights.values())
        self.tensors = weights
        self.capacity = capacity
        self.width = config["d_model"]

    def constant(self, source, dtype=np.float32):
        value = np.ascontiguousarray(source, dtype=dtype)
        self.weights.append(value)
        return self.net.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def binary(self, left, right, operation=trt.ElementWiseOperation.SUM):
        return self.net.add_elementwise(left, right, operation).get_output(0)

    def reshape(self, tensor, shape, transpose=None):
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def slice(self, tensor, start, size):
        return self.net.add_slice(tensor, start, size, (1,) * len(size)).get_output(0)

    def matmul(self, left, right, transpose=False):
        mode = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(left, trt.MatrixOperation.NONE, right, mode).get_output(0)

    def norm(self, tensor, prefix):
        scale = self.constant(self.tensors[prefix + ".weight"][None, :])
        bias = self.constant(self.tensors[prefix + ".bias"][None, :])
        layer = self.net.add_normalization(tensor, scale, bias, 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def linear(self, tensor, prefix):
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(prefix):
            value = self.quant_ctx.linear(trt, self.net, tensor, prefix)
        else:
            weight = self.constant(self.tensors[prefix + ".weight"])
            value = self.matmul(tensor, weight, transpose=True)
        bias = self.tensors.get(prefix + ".bias")
        return self.binary(value, self.constant(bias[None, :])) if bias is not None else value

    def feed_forward(self, tensor, prefix):
        normal = self.norm(tensor, prefix + ".final_layer_norm")
        hidden = self.linear(normal, prefix + ".fc1")
        hidden = self.net.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
        return self.binary(tensor, self.linear(hidden, prefix + ".fc2"))

    def attention(self, query, key, value, query_length, key_length, heads, mask, prefix):
        dim = self.width // heads
        query, key, value = (
            self.reshape(tensor, (length, heads, dim), (1, 0, 2))
            for tensor, length in ((query, query_length), (key, key_length), (value, key_length))
        )
        query = self.binary(query, self.constant([[[dim ** -0.5]]]), trt.ElementWiseOperation.PROD)
        scores = self.matmul(query, key, transpose=True)
        masked = self.net.add_select(mask, scores, self.constant([[[-np.inf]]])).get_output(0)
        probability = self.net.add_softmax(masked)
        probability.axes = 1 << 2
        context = self.matmul(probability.get_output(0), value)
        merged = self.net.add_shuffle(context)
        merged.first_transpose = (1, 0, 2)
        merged.reshape_dims = (query_length, self.width)
        return self.linear(merged.get_output(0), prefix + ".out_proj")

    def project_qkv(self, tensor, prefix):
        return tuple(self.linear(tensor, f"{prefix}.{component}_proj") for component in "qkv")

    def emit(self, tensor, name):
        tensor.name = name
        self.net.mark_output(tensor)

    def subsample(self, tensor, valid):
        frames = MAX_FRAMES
        for index in range(self.config["num_conv_layers"]):
            prefix = f"model.encoder.conv.conv_layers.{index}"
            weight = self.tensors[prefix + ".weight"]
            bias = self.tensors[prefix + ".bias"]
            outputs, _, kernel = weight.shape
            convolution = self.net.add_convolution_nd(
                tensor, outputs, (kernel, 1), trt.Weights(weight), trt.Weights(bias)
            )
            convolution.padding_nd = (kernel // 2, 0)
            convolution.stride_nd = (2, 1)
            frames = (frames + 1) // 2
            valid = self.binary(valid, self.constant([1], np.int32))
            valid = self.binary(valid, self.constant([2], np.int32), trt.ElementWiseOperation.FLOOR_DIV)
            channels = outputs // 2
            size = (1, channels, frames, 1)
            result = convolution.get_output(0)
            lhs = self.slice(result, (0, 0, 0, 0), size)
            rhs = self.slice(result, (0, channels, 0, 0), size)
            gate = self.net.add_activation(rhs, trt.ActivationType.SIGMOID).get_output(0)
            tensor = self.binary(lhs, gate, trt.ElementWiseOperation.PROD)
            indices = self.constant(np.arange(frames), np.int32)
            mask = self.binary(indices, valid, trt.ElementWiseOperation.LESS)
            # The next convolution must see zero past the real frame boundary,
            # including padding produced by the current convolution's bias.
            tensor = self.net.add_select(
                self.reshape(mask, (1, 1, frames, 1)), tensor, self.constant([[[[0.0]]]])
            ).get_output(0)
        return self.reshape(tensor, (self.width, frames), (1, 0)), mask

    def encoder(self):
        features = self.net.add_input("input_features", trt.float32, (1, MEL_BINS, MAX_FRAMES, 1))
        lengths = self.net.add_input("frame_count", trt.int32, (1,))
        tensor, mask = self.subsample(features, lengths)
        pad = self.config["pad_token_id"]
        table = positions(ENCODER_FRAMES, self.width, pad)[pad + 1:]
        embedding = self.net.add_select(
            self.reshape(mask, (ENCODER_FRAMES, 1)), self.constant(table), self.constant([[0.0]])
        ).get_output(0)
        tensor = self.binary(tensor, self.constant([[self.width ** 0.5]]), trt.ElementWiseOperation.PROD)
        tensor = self.binary(tensor, embedding)
        attention_mask = self.reshape(mask, (1, 1, ENCODER_FRAMES))
        heads = self.config["encoder_attention_heads"]
        for layer in range(self.config["encoder_layers"]):
            prefix = f"model.encoder.layers.{layer}"
            normalized = self.norm(tensor, prefix + ".self_attn_layer_norm")
            qkv = self.project_qkv(normalized, prefix + ".self_attn")
            attended = self.attention(
                *qkv, ENCODER_FRAMES, ENCODER_FRAMES, heads, attention_mask, prefix + ".self_attn"
            )
            tensor = self.feed_forward(self.binary(tensor, attended), prefix)
        self.emit(self.norm(tensor, "model.encoder.layer_norm"), "encoder_hidden_states")

    def decoder_embedding(self, ids, position):
        lookup = self.constant(self.tensors["model.decoder.embed_tokens.weight"])
        embedding = self.net.add_gather(lookup, ids, 0).get_output(0)
        embedding = self.binary(
            embedding, self.constant([[self.width ** 0.5]]), trt.ElementWiseOperation.PROD
        )
        pad = self.config["pad_token_id"]
        position = self.binary(position, self.constant([pad + 1], np.int32))
        is_pad = self.binary(ids, self.constant([pad], np.int32), trt.ElementWiseOperation.EQUAL)
        index = self.net.add_select(is_pad, self.constant([pad], np.int32), position).get_output(0)
        table = self.constant(positions(self.capacity, self.width, pad))
        return self.binary(embedding, self.net.add_gather(table, index, 0).get_output(0))

    def decoder(self):
        ids = self.net.add_input("input_ids", trt.int32, (1,))
        position = self.net.add_input("position", trt.int32, (1,))
        encoder = self.net.add_input("encoder_hidden_states", trt.float32, (ENCODER_FRAMES, self.width))
        encoder_mask = self.net.add_input("encoder_mask", trt.int32, (1, 1, ENCODER_FRAMES))
        encoder_mask = self.binary(
            encoder_mask, self.constant([[[0]]], np.int32), trt.ElementWiseOperation.GREATER
        )
        tensor = self.decoder_embedding(ids, position)
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        allowed = self.net.add_unary(future, trt.UnaryOperation.NOT).get_output(0)
        self_mask = self.reshape(allowed, (1, 1, self.capacity))
        insert = self.reshape(
            self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1)
        )
        heads = self.config["decoder_attention_heads"]
        for layer in range(self.config["decoder_layers"]):
            prefix = f"model.decoder.layers.{layer}"
            normalized = self.norm(tensor, prefix + ".self_attn_layer_norm")
            query, key, value = self.project_qkv(normalized, prefix + ".self_attn")
            cache = []
            for component, current in (("k", key), ("v", value)):
                prior = self.net.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, self.width))
                output = self.net.add_select(insert, current, prior).get_output(0)
                self.emit(output, f"present_{component}_{layer}")
                cache.append(output)
            tensor = self.binary(tensor, self.attention(
                query, *cache, 1, self.capacity, heads, self_mask, prefix + ".self_attn"
            ))
            cross = prefix + ".encoder_attn"
            normalized = self.norm(tensor, cross + "_layer_norm")
            query = self.linear(normalized, cross + ".q_proj")
            key = self.linear(encoder, cross + ".k_proj")
            value = self.linear(encoder, cross + ".v_proj")
            tensor = self.binary(tensor, self.attention(
                query, key, value, 1, ENCODER_FRAMES, heads, encoder_mask, cross
            ))
            tensor = self.feed_forward(tensor, prefix)
        self.emit(self.linear(self.norm(tensor, "model.decoder.layer_norm"), "lm_head"), "logits")


def compile_engine(config, weights, capacity, component, verbose, quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if quant_ctx is not None:
        quant_ctx.configure_build(trt, options)
    graph = Graph(network, config, weights, capacity, quant_ctx)
    getattr(graph, component)()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"Speech2Text TensorRT {component} build failed")
    return bytes(plan)
