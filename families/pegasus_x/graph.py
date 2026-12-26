# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graphs for PEGASUS-X.

The projections (including the vocabulary projection), attention and ReLU run in the build
precision (fp16 by default, or fp32). The embedding sums, the residual stream, the layer norms and
every engine input and output stay float32 at both precisions, so the runtime is the same for
every precision.
"""

import numpy as np
import tensorrt as trt

from .config import Config, sinusoidal_positions

# Work type and numpy storage type of the projections and attention per build precision.
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}
# Additive mask value of the 16-bit attention; float32 masks use -1e9, which overflows fp16.
_FP16_MASK = -3.0e4
# The outputs of the attention output projections and of fc2, which write into the residual
# stream, reach about 5e4 in PEGASUS-X (close to the fp16 limit of 65504). In 16-bit builds their
# weights and biases are stored divided by this power of two (exact: only the exponent changes),
# and the float32 residual update is multiplied back.
RESIDUAL_SCALE = 32.0


class Graph:
    def __init__(self, network, cfg: Config, weights, precision="fp32"):
        self.network = network
        self.cfg = cfg
        self.weights = weights
        self.work, self.work_numpy = PRECISIONS[precision]
        self.residual_scale = 1.0 if self.work == trt.float32 else RESIDUAL_SCALE
        self.storage = []
        self.parameters = {}

    def constant(self, values, dtype=np.float32):
        array = np.ascontiguousarray(values, dtype=dtype)
        self.storage.append(array)
        return self.network.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def parameter(self, name, shape, *, work=False, divisor=1.0):
        """A checkpoint tensor (divided by ``divisor``) as a float32 or work-type constant."""
        key = (name, work, divisor)
        if key not in self.parameters:
            value = self.weights[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(
                    f"Invalid PEGASUS-X parameter {name}: expected finite values of shape {shape}"
                )
            if divisor != 1.0:
                value = np.asarray(value, dtype=np.float32) / np.float32(divisor)
            self.parameters[key] = self.constant(value, self.work_numpy if work else np.float32)
        return self.parameters[key]

    def cast(self, tensor, dtype):
        # Always add the cast: TensorRT removes a cast to the same type.
        return self.network.add_cast(tensor, dtype).get_output(0)

    def work_mask(self, mask):
        """A float32 additive mask in the work type; 16-bit masks saturate at -3e4, not -1e9."""
        if self.work == trt.float32:
            return mask
        floor = self.constant(np.full((1,) * len(mask.shape), _FP16_MASK, dtype=np.float32))
        return self.cast(self.binary(mask, floor, trt.ElementWiseOperation.MAX), self.work)

    def residual(self, stream, update):
        """Add a work-type update, scaled down by ``residual_scale``, to the float32 stream."""
        update = self.cast(update, trt.float32)
        if self.residual_scale != 1.0:
            scale = self.constant([[self.residual_scale]])
            update = self.binary(update, scale, trt.ElementWiseOperation.PROD)
        return self.binary(stream, update)

    def reshape(self, tensor, shape, *, before=None, after=None):
        layer = self.network.add_shuffle(tensor)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def rows(self, tensor, start, size):
        shape = tuple(tensor.shape)
        return self.network.add_slice(
            tensor, (start,) + (0,) * (len(shape) - 1), (size,) + shape[1:], (1,) * len(shape)
        ).get_output(0)

    def concat(self, tensors, axis):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def binary(self, left, right, op=trt.ElementWiseOperation.SUM):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def matmul(self, left, right, *, transpose=False):
        second = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(
            left, trt.MatrixOperation.NONE, right, second
        ).get_output(0)

    def linear(self, tensor, name, output_width, *, bias=False, divisor=1.0):
        """``(tensor @ weight.T (+ bias)) / divisor`` of a work-type tensor, in the work type."""
        kernel = self.parameter(
            name + ".weight", (output_width, tensor.shape[-1]), work=True, divisor=divisor
        )
        result = self.matmul(tensor, kernel, transpose=True)
        if bias:
            bias_tensor = self.parameter(
                name + ".bias", (output_width,), work=True, divisor=divisor
            )
            result = self.binary(result, self.reshape(bias_tensor, (1, output_width)))
        return result

    def residual_linear(self, tensor, name, *, bias=False):
        """A projection into the residual stream, divided by ``residual_scale``."""
        return self.linear(tensor, name, self.cfg.width, bias=bias, divisor=self.residual_scale)

    def norm(self, tensor, name):
        """Float32 layer norm of a float32 tensor."""
        width = self.cfg.width
        scale = self.reshape(self.parameter(name + ".weight", (width,)), (1, width))
        bias = self.reshape(self.parameter(name + ".bias", (width,)), (1, width))
        layer = self.network.add_normalization(tensor, scale, bias, 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def embeddings(self, tokens, positions, table_rows, side):
        cfg = self.cfg
        name = f"model.{side}.embed_tokens.weight"
        # The table is stored in the work type; the scaled sum is float32.
        embedding = self.parameter(name, (cfg.vocab_size, cfg.width), work=True)
        token = self.cast(self.network.add_gather(embedding, tokens, 0).get_output(0), trt.float32)
        scaled = self.binary(
            token, self.constant([[cfg.embedding_scale]]), trt.ElementWiseOperation.PROD
        )
        table = self.constant(sinusoidal_positions(table_rows, cfg.width))
        pos = self.network.add_gather(table, positions, 0).get_output(0)
        return self.binary(scaled, pos)

    def heads(self, tensor, heads):
        return self.reshape(
            tensor, (tensor.shape[0], heads, self.cfg.width // heads), after=(1, 0, 2)
        )

    def apply_attention(self, query, key, value, mask):
        scores = self.matmul(query, key, transpose=True)
        scores = self.binary(scores, self.work_mask(mask))
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << (len(scores.shape) - 1)
        return self.matmul(softmax.get_output(0), value)

    def project_heads(self, tensor, name, heads):
        return self.heads(self.linear(tensor, name, self.cfg.width), heads)

    def scale_query(self, query):
        return self.binary(
            query,
            self.constant([[[query.shape[-1] ** -0.5]]], self.work_numpy),
            trt.ElementWiseOperation.PROD,
        )

    def merge_heads(self, tensor, rows):
        return self.reshape(tensor, (rows, self.cfg.width), before=(1, 0, 2))

    def attention(self, query_input, key_input, value_input, mask, name, heads):
        query = self.scale_query(self.project_heads(query_input, name + ".q_proj", heads))
        key = self.heads(key_input, heads)
        value = self.heads(value_input, heads)
        hidden = self.merge_heads(
            self.apply_attention(query, key, value, mask), query_input.shape[0]
        )
        return self.residual_linear(hidden, name + ".out_proj")

    def feed_forward(self, tensor, name, intermediate_width):
        normalized = self.cast(self.norm(tensor, name + ".final_layer_norm"), self.work)
        hidden = self.linear(normalized, name + ".fc1", intermediate_width, bias=True)
        hidden = self.network.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
        return self.residual(tensor, self.residual_linear(hidden, name + ".fc2", bias=True))

    def mask_global_and_local(self, mask, local_rows):
        prefix = self.constant(np.zeros(self.cfg.global_tokens, dtype=np.float32))
        local = self.reshape(mask, (local_rows,))
        return self.reshape(
            self.concat([prefix, local], 0), (1, 1, self.cfg.global_tokens + local_rows)
        )

    def block_attention(self, local, global_states, mask, name):
        cfg = self.cfg
        heads = cfg.encoder_heads
        head_width = cfg.width // heads
        local_rows = local.shape[0]
        blocks = local_rows // cfg.block_size
        local_q, local_k, local_v = (
            self.project_heads(local, f"{name}.{component}_proj", heads)
            for component in ("q", "k", "v")
        )
        global_q, global_k, global_v = (
            self.project_heads(global_states, f"{name}.{component}_proj", heads)
            for component in ("q", "k", "v")
        )
        global_context = self.apply_attention(
            self.scale_query(global_q),
            self.concat([global_k, local_k], 1),
            self.concat([global_v, local_v], 1),
            self.mask_global_and_local(mask, local_rows),
        )

        block_shape = (heads, blocks, cfg.block_size, head_width)
        block_q = self.reshape(self.scale_query(local_q), block_shape)
        block_k = self.reshape(local_k, block_shape)
        block_v = self.reshape(local_v, block_shape)
        wide_shape = (heads, 1, cfg.global_tokens, head_width)
        wide_k = self.reshape(global_k, wide_shape)
        wide_v = self.reshape(global_v, wide_shape)
        local_context = self.local_attention(
            block_q, block_k, block_v, wide_k, wide_v, mask, blocks
        )

        # [head, block, token, channel] -> [token, width].
        local_hidden = self.reshape(local_context, (local_rows, cfg.width), before=(1, 2, 0, 3))
        global_hidden = self.merge_heads(global_context, cfg.global_tokens)
        return (
            self.residual_linear(local_hidden, name + ".out_proj"),
            self.residual_linear(global_hidden, name + ".out_proj"),
        )

    def local_attention(self, query, key, value, global_key, global_value, mask, blocks):
        cfg = self.cfg
        global_scores = self.matmul(query, global_key, transpose=True)
        local_scores = self.matmul(query, key, transpose=True)
        scores = self.concat([global_scores, local_scores], 3)
        prefix = self.constant(np.zeros((1, blocks, 1, cfg.global_tokens), dtype=np.float32))
        suffix = self.reshape(mask, (1, blocks, 1, cfg.block_size))
        scores = self.binary(scores, self.work_mask(self.concat([prefix, suffix], 3)))
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 3
        probabilities = softmax.get_output(0)
        base = (cfg.encoder_heads, blocks, cfg.block_size)
        global_prob = self.network.add_slice(
            probabilities, (0, 0, 0, 0), base + (cfg.global_tokens,), (1, 1, 1, 1)
        ).get_output(0)
        local_prob = self.network.add_slice(
            probabilities, (0, 0, 0, cfg.global_tokens), base + (cfg.block_size,), (1, 1, 1, 1)
        ).get_output(0)
        return self.binary(self.matmul(global_prob, global_value), self.matmul(local_prob, value))

    def encoder(self):
        cfg = self.cfg
        rows = cfg.source_rows
        ids = self.network.add_input("source_ids", trt.int32, (rows,))
        mask = self.network.add_input("source_mask", trt.float32, (rows,))
        local = self.embeddings(ids, self.constant(np.arange(rows), np.int32), rows, "encoder")
        global_states = self.parameter(
            "model.encoder.embed_global.weight", (cfg.global_tokens, cfg.width)
        )
        for layer in range(cfg.encoder_layers):
            prefix = f"model.encoder.layers.{layer}"
            local_norm = self.cast(self.norm(local, prefix + ".self_attn_layer_norm"), self.work)
            global_norm = self.cast(
                self.norm(global_states, prefix + ".global_self_attn_layer_norm"), self.work
            )
            shift = cfg.stagger(layer)
            attention_mask = mask
            if shift:
                padding = self.constant(np.zeros((shift, cfg.width)), self.work_numpy)
                excluded = self.constant(np.full(shift, -1e9, dtype=np.float32))
                local_norm = self.concat([padding, local_norm, padding], 0)
                attention_mask = self.concat([excluded, mask, excluded], 0)
            local_update, global_update = self.block_attention(
                local_norm, global_norm, attention_mask, prefix + ".self_attn"
            )
            if shift:
                local_update = self.rows(local_update, shift, rows)
            local = self.feed_forward(self.residual(local, local_update), prefix, cfg.encoder_ffn)
            global_states = self.feed_forward(
                self.residual(global_states, global_update), prefix, cfg.encoder_ffn
            )
        self.output(self.norm(local, "model.encoder.layer_norm"), "encoder_output")

    def decoder(self):
        cfg = self.cfg
        ids = self.network.add_input("decoder_id", trt.int32, (1,))
        position = self.network.add_input("position", trt.int32, (1,))
        memory = self.cast(
            self.network.add_input("encoder_output", trt.float32, (cfg.source_rows, cfg.width)),
            self.work,
        )
        source_mask = self.network.add_input("source_mask", trt.float32, (cfg.source_rows,))
        cross_mask = self.reshape(source_mask, (1, 1, cfg.source_rows))
        positions = self.constant(np.arange(cfg.decoder_limit), np.int32)
        future = self.binary(positions, position, trt.ElementWiseOperation.GREATER)
        future_fp32 = self.network.add_cast(future, trt.float32).get_output(0)
        mask = self.binary(future_fp32, self.constant([-1e9]), trt.ElementWiseOperation.PROD)
        mask = self.reshape(mask, (1, 1, cfg.decoder_limit))
        insert = self.binary(positions, position, trt.ElementWiseOperation.EQUAL)
        insert = self.reshape(insert, (cfg.decoder_limit, 1))
        hidden = self.embeddings(ids, position, cfg.decoder_limit, "decoder")
        for layer in range(cfg.decoder_layers):
            name = f"model.decoder.layers.{layer}"
            hidden = self.decoder_layer(hidden, memory, insert, mask, cross_mask, name, layer)
        normalized = self.cast(self.norm(hidden, "model.decoder.layer_norm"), self.work)
        logits = self.linear(normalized, "lm_head", cfg.vocab_size)
        self.output(self.cast(logits, trt.float32), "logits")

    def decoder_layer(self, hidden, memory, insert, mask, cross_mask, name, layer):
        cfg = self.cfg
        normalized = self.cast(self.norm(hidden, name + ".self_attn_layer_norm"), self.work)
        cache = []
        for kind in ("k", "v"):
            past = self.network.add_input(
                f"past_{kind}_{layer}", trt.float32, (cfg.decoder_limit, cfg.width)
            )
            current = self.linear(normalized, f"{name}.self_attn.{kind}_proj", cfg.width)
            current = self.cast(current, trt.float32)
            present = self.network.add_select(insert, current, past).get_output(0)
            self.output(present, f"present_{kind}_{layer}")
            cache.append(self.cast(present, self.work))
        update = self.attention(normalized, *cache, mask, name + ".self_attn", cfg.decoder_heads)
        hidden = self.residual(hidden, update)
        normalized = self.cast(self.norm(hidden, name + ".encoder_attn_layer_norm"), self.work)
        key = self.linear(memory, name + ".encoder_attn.k_proj", cfg.width)
        value = self.linear(memory, name + ".encoder_attn.v_proj", cfg.width)
        update = self.attention(
            normalized, key, value, cross_mask, name + ".encoder_attn", cfg.decoder_heads
        )
        return self.feed_forward(self.residual(hidden, update), name, cfg.decoder_ffn)

    def output(self, tensor, name):
        tensor.name = name
        self.network.mark_output(tensor)
