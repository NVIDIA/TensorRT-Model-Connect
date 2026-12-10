# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LongT5 transient-global encoder and precomputed decoder cross-attention projections."""

from dataclasses import dataclass

import numpy as np
import tensorrt as trt

from .attention_geometry import local_windows, relative_buckets
from .config import LongT5Config
from .graph import EW, Graph, network_builder, serialize
from .weights import ENCODER_ATTENTION


@dataclass
class EncoderAttention:
    config: LongT5Config
    graph: Graph
    slots: int

    def prepare(self, source_length, full_blocks):
        cfg, g = self.config, self.graph
        block = cfg.local_block_size
        blocks, globals_count = self.slots // block, self.slots // cfg.global_block_size
        self.query_shape = (blocks, block, cfg.heads, cfg.head_dim)
        self.key_shape = (blocks, 3 * block, cfg.heads, cfg.head_dim)
        self.global_shape = (1, globals_count, cfg.heads, cfg.head_dim)

        positions = np.arange(self.slots, dtype=np.int32)
        length = g.reshape(source_length, (1, 1))
        valid_tokens = g.binary(g.constant(positions[:, None], np.int32), length, EW.LESS)
        full_blocks = g.reshape(full_blocks, (1, 1))
        last_block = g.binary(full_blocks, g.scalar(1, dtype=np.int32), EW.SUB)
        proposed = g.constant((positions // cfg.global_block_size)[None, :], np.int32)
        group = g.binary(proposed, last_block, EW.MIN)
        global_positions = np.arange(globals_count, dtype=np.int32)
        global_ids = g.constant(global_positions[:, None], np.int32)
        valid_globals = g.binary(global_ids, full_blocks, EW.LESS)

        in_group = g.binary(global_ids, group, EW.EQUAL)
        valid_members = g.binary(in_group, g.reshape(valid_tokens, (1, self.slots)), EW.AND)
        self.aggregate = g.network.add_cast(valid_members, g.work).get_output(0)
        self.valid_tokens = valid_tokens

        indices, relative = local_windows(blocks, block)
        self.local_indices = g.constant(indices.clip(0, self.slots - 1), np.int32)
        local_exists = g.binary(
            g.constant(indices.reshape(blocks, 1, 1, -1), np.int32),
            g.reshape(source_length, (1, 1, 1, 1)),
            EW.LESS,
        )
        local_in_range = g.constant(
            (indices[:, None, None, :] >= 0) & (np.abs(relative)[None, None, :, :] < block),
            np.int32,
        )
        local_in_range = g.network.add_cast(local_in_range, trt.bool).get_output(0)
        local_visible = g.binary(local_in_range, local_exists, EW.AND)
        global_flags = g.reshape(valid_globals, (1, 1, 1, globals_count))
        global_visible = g.binary(
            global_flags, g.reshape(valid_tokens, (blocks, 1, block, 1)), EW.AND
        )
        self.visible = g.concat([local_visible, global_visible], 3)

        prefix = f"encoder.block.0.layer.0.{ENCODER_ATTENTION}"
        buckets = self._buckets(relative)
        local = g.weights[f"{prefix}.relative_attention_bias.weight"][buckets]
        local_bias = g.constant(local.transpose(2, 0, 1)[None, ...])
        local_bias = g.sum(local_bias, g.constant(np.zeros((blocks, 1, 1, 1))))
        relative = global_positions[None, :] - np.arange(-1, globals_count)[:, None]
        side = g.weights[f"{prefix}.global_relative_attention_bias.weight"][self._buckets(relative)]
        side_table = g.constant(side.transpose(0, 2, 1))
        group_row = g.reshape(g.sum(group, g.scalar(1, dtype=np.int32)), (self.slots,))
        side_bias = g.gather(side_table, group_row)
        side_bias = g.reshape(side_bias, (blocks, block, cfg.heads, globals_count), (0, 2, 1, 3))
        self.bias = g.concat([local_bias, side_bias], 3)
        self.block_broadcast = g.constant(np.zeros((blocks, 1, 1, 1)))

    def _buckets(self, positions):
        cfg = self.config
        return relative_buckets(positions, cfg.buckets, cfg.bucket_distance, bidirectional=True)

    def _keys_and_values(self, hidden, aggregates, k_prefix, v_prefix):
        g = self.graph
        local_k, local_v = g.linear_group(hidden, [k_prefix, v_prefix])
        side_k, side_v = g.linear_group(aggregates, [k_prefix, v_prefix])
        outputs = []
        for local_proj, side_proj in ((local_k, side_k), (local_v, side_v)):
            local = g.reshape(
                g.gather(local_proj, self.local_indices), self.key_shape, (0, 2, 1, 3)
            )
            side = g.reshape(side_proj, self.global_shape, (0, 2, 1, 3))
            outputs.append(g.concat([local, g.sum(side, self.block_broadcast)], 2))
        return outputs

    def __call__(self, hidden, prefix):
        cfg, g = self.config, self.graph
        normalized = g.rms_norm(hidden, f"{prefix}.layer_norm")
        name = f"{prefix}.{ENCODER_ATTENTION}"
        # Orphan tokens join the last full block. Padding and sources shorter
        # than one global block contribute to no aggregate.
        padded_zero = g.select(self.valid_tokens, normalized, g.scalar(0.0))
        aggregates = g.rms_norm(
            g.matmul(self.aggregate, padded_zero), f"{name}.global_input_layer_norm"
        )
        queries = g.reshape(g.linear(normalized, f"{name}.q"), self.query_shape, (0, 2, 1, 3))
        keys, values = self._keys_and_values(padded_zero, aggregates, f"{name}.k", f"{name}.v")
        rows = g.attend(queries, keys, values, self.bias, self.visible)
        shuffle = g.network.add_shuffle(rows)
        shuffle.first_transpose = (0, 2, 1, 3)
        shuffle.reshape_dims = (self.slots, cfg.attention_width)
        return g.sum(hidden, g.linear(shuffle.get_output(0), f"{name}.o"))


def build_encoder(config, weights, slots, verbose, precision="fp32", fp8_scales=None):
    _logger, builder, network, options = network_builder(verbose)
    if fp8_scales:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(network, weights, config.epsilon, precision, fp8_scales)
    token_ids = network.add_input("input_ids", trt.int32, (slots,))
    source_length = network.add_input("source_length", trt.int32, (1,))
    full_blocks = network.add_input("full_blocks", trt.int32, (1,))
    attention = EncoderAttention(config, g, slots)
    attention.prepare(source_length, full_blocks)
    hidden = g.gather(g.constant(weights["shared.weight"]), token_ids)
    for layer in range(config.encoder_layers):
        prefix = f"encoder.block.{layer}.layer"
        hidden = attention(hidden, f"{prefix}.0")
        hidden = g.feed_forward(hidden, f"{prefix}.1")
    hidden = g.rms_norm(hidden, "encoder.final_layer_norm")
    hidden = g.select(attention.valid_tokens, hidden, g.scalar(0.0))
    cross_specs = [
        (layer, role, f"decoder.block.{layer}.layer.1.EncDecAttention.{role}")
        for layer in range(config.decoder_layers)
        for role in ("k", "v")
    ]
    cross_tensors = g.linear_group(hidden, [prefix for _, _, prefix in cross_specs])
    for (layer, role, _), tensor in zip(cross_specs, cross_tensors):
        # The cross-attention keys and values leave the engine as float32.
        g.output(g.cast(tensor, trt.float32), f"cross_{role}_{layer}")
    return serialize(builder, network, options, "encoder")
