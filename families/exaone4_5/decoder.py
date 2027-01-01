# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A single EXAONE decoder engine serves chunked prefill and one-row decode."""

import numpy as np
import tensorrt as trt

from .checkpoint import BF16, TEXT
from .graph import (
    attention,
    build_plan,
    heads_to_rows,
    last_row,
    record_output,
    rows_to_heads,
    swiglu,
)
from .quantization import fp8_linear, quantize_activation
from .rope import text_rope_tables

PREFILL_CHUNK = 64


def attention_masks(net, positions, key_positions, valid_rows, window):
    """Masks use absolute cache positions. Keep the current token in either mask."""
    ops = trt.ElementWiseOperation
    queries = net.reshape(positions, (1, 1, 1, -1, 1))
    keys = net.reshape(key_positions, (1, 1, 1, 1, -1))
    full = net.binary(queries, keys, ops.GREATER)
    same = net.binary(queries, keys, ops.EQUAL)
    full = net.binary(full, same, ops.OR)
    local = net.binary(
        net.binary(queries, keys, ops.SUB),
        net.constant(np.full((1,) * 5, window, dtype=np.int32)),
        ops.LESS,
    )
    active = net.binary(
        net.reshape(key_positions, (1, 1, 1, -1, 1)),
        net.reshape(valid_rows, (1,) * 5),
        ops.LESS,
    )
    return full, net.binary(full, local, ops.AND), active


def _active_cache(net, cache, key_positions, active, kv_heads, dim):
    shape = net.network.add_shape(cache).get_output(0)
    leading = net.network.add_slice(shape, (0,), (2,), (1,)).get_output(0)
    trailing = net.network.add_slice(shape, (3,), (1,), (1,)).get_output(0)
    rows = net.network.add_shape(key_positions).get_output(0)
    size = net.network.add_concatenation([leading, rows, trailing])
    size.axis = 0
    layer = net.network.add_slice(cache, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
    layer.set_input(2, size.get_output(0))
    sliced = net.reshape(layer.get_output(0), (1, kv_heads, 1, -1, dim))
    sanitized = net.network.add_select(
        active, sliced, net.constant(np.zeros((1,) * 5, dtype=BF16))
    ).get_output(0)
    return net.reshape(sanitized, (1, kv_heads, -1, dim))


def _rotate(net, tensor, cos, sin, positions, dim):
    layer = net.network.add_rotary_embedding(tensor, cos, sin, False, dim)
    layer.set_input(3, positions)
    return layer.get_output(0)


def _layer(net, ck, cfg, hidden, index, caches, geometry, fp8=None):
    prefix = f"{TEXT}.layers.{index}"
    dim, width = cfg.head_dim, cfg.hidden_size

    def weight(name):
        return ck.get(f"{prefix}.{name}.weight")

    def mlp(inputs, scale_name, names):
        """BF16 GEMMs, or FP8 GEMMs sharing one static Quantize of their common input."""
        if fp8 is None:
            return [net.linear(inputs, weight(name)) for name in names]
        quantized = quantize_activation(net, inputs, fp8.scale(index, scale_name))
        return [fp8_linear(net, quantized, weight(name)) for name in names]

    q = net.reshape(net.linear(hidden, weight("self_attn.q_proj")), (0, cfg.heads, dim))
    k = net.reshape(net.linear(hidden, weight("self_attn.k_proj")), (0, cfg.kv_heads, dim))
    q = net.rms_norm(q, weight("self_attn.q_norm"), cfg.rms_eps, axis=2)
    k = net.rms_norm(k, weight("self_attn.k_norm"), cfg.rms_eps, axis=2)
    q = rows_to_heads(net, q, cfg.heads, dim)
    k = rows_to_heads(net, k, cfg.kv_heads, dim)
    v = rows_to_heads(net, net.linear(hidden, weight("self_attn.v_proj")), cfg.kv_heads, dim)
    positions, key_positions, index_input, cos, sin, full, local, active = geometry
    is_local = cfg.local_attention[index]
    if is_local:
        q = _rotate(net, q, cos, sin, positions, dim)
        k = _rotate(net, k, cos, sin, positions, dim)
    updates = []
    for cache, rows, stem in zip(caches, (k, v), ("k", "v"), strict=True):
        update = net.network.add_kv_cache_update(cache, rows, index_input, trt.KVCacheMode.LINEAR)
        if update is None:
            raise RuntimeError("TensorRT rejected EXAONE's in-place cache update")
        present = update.get_output(0)
        record_output(net.network, f"present_{stem}_{index}", present)
        updates.append(_active_cache(net, present, key_positions, active, cfg.kv_heads, dim))
    context = attention(
        net, q, updates[0], updates[1], cfg.heads, cfg.kv_heads, dim, local if is_local else full
    )
    output = net.linear(heads_to_rows(net, context, width), weight("self_attn.o_proj"))
    hidden = net.add(
        hidden, net.rms_norm(output, weight("post_attention_layernorm"), cfg.rms_eps, axis=1)
    )
    activated = swiglu(net, *mlp(hidden, "gate_up", ("mlp.gate_proj", "mlp.up_proj")))
    (output,) = mlp(activated, "down", ("mlp.down_proj",))
    return net.add(
        hidden, net.rms_norm(output, weight("post_feedforward_layernorm"), cfg.rms_eps, axis=1)
    )


def build_decoder(ck, config, capacity, verbose, fp8=None):
    """``fp8`` is a :class:`.quantization.Fp8Context` for FP8 MLP projections, else BF16."""
    text = config.text
    dim, width = text.head_dim, text.hidden_size
    chunk = min(PREFILL_CHUNK, capacity)

    def populate(net):
        network = net.network
        embeddings = network.add_input("inputs_embeds", trt.bfloat16, (-1, width))
        positions = network.add_input("position_id", trt.int32, (-1,))
        write_index = network.add_input("cache_write_indices", trt.int32, (1,))
        valid_rows = network.add_input("key_value_lengths", trt.int32, (1,))
        key_positions = network.add_input("key_positions", trt.int32, (-1,))
        full, local, active = attention_masks(
            net, positions, key_positions, valid_rows, text.sliding_window
        )
        cos, sin = text_rope_tables(text.rope, dim, capacity)
        geometry = (
            net.reshape(positions, (1, -1)),
            key_positions,
            write_index,
            net.constant(cos.astype(BF16)),
            net.constant(sin.astype(BF16)),
            full,
            local,
            active,
        )
        hidden = embeddings
        cache_shape = (1, text.kv_heads, capacity, dim)
        for index in range(len(text.local_attention)):
            caches = [
                network.add_input(f"cache_{stem}_{index}", trt.bfloat16, cache_shape)
                for stem in ("k", "v")
            ]
            hidden = _layer(net, ck, text, hidden, index, caches, geometry, fp8)
        normalized = net.rms_norm(
            last_row(net, hidden, width), ck.get(f"{TEXT}.norm.weight"), text.rms_eps, axis=1
        )
        lm_head = ck.get("lm_head.weight")
        logits = network.add_matrix_multiply(
            net.cast(normalized, trt.float32),
            trt.MatrixOperation.NONE,
            net.cast(net.constant(lm_head), trt.float32),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        record_output(network, "logits", logits)

    shapes = {
        "inputs_embeds": ((1, width), (chunk, width), (chunk, width)),
        "position_id": ((1,), (chunk,), (chunk,)),
        "key_positions": ((1,), (min(256, capacity),), (capacity,)),
    }
    return build_plan(populate, shapes, verbose, detailed=fp8 is not None)
