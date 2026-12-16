# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select packed E4M3 expert weights and evaluate block-scaled projections."""

import numpy as np

from .config import EXPERTS, EXPERTS_PER_TOKEN, EXPERT_WIDTH, WIDTH
from .fp8 import BLOCK_SIZE, E4M3, E4M3_MAX, MIN_SCALE, activation_midpoints
from .weights import BlockWeight


def _round_activations(graph, rows, features):
    g = graph
    values = g.reshape(g.f32(rows), (-1, features // BLOCK_SIZE, BLOCK_SIZE))
    magnitude = g.unary(values, "ABS")
    mx = g.reduce(magnitude, "MAX", 2, keepdims=True)
    tiled = (1, 1, 1)
    floor = g.constant(np.full(tiled, MIN_SCALE, np.float32))
    max_code = g.constant(np.full(tiled, E4M3_MAX, np.float32))
    one = g.constant(np.ones(tiled, np.float32))
    floor_cutoff = g.constant(E4M3_MAX * MIN_SCALE, np.float32)
    use_floor = g.elt(mx, floor_cutoff, "LESS")
    # Integrate the scale floor into the division. A constant divisor is
    # lowered to reciprocal multiplication and can move an exact FP8 midpoint.
    divisor = g.select(use_floor, one, max_code)
    scale = g.elt(g.select(use_floor, floor, mx), divisor, "DIV")
    scaled = g.elt(magnitude, scale, "DIV")

    # Binary search the representable E4M3 magnitudes. Exact midpoint ties
    # choose the code with an even low mantissa bit.
    magnitudes, midpoints, ties = activation_midpoints()
    midpoint = g.constant(midpoints)
    tie = g.constant(ties.astype(np.int32))
    code = g.constant(np.zeros((1, 1, 1), np.int32))
    for step in (64, 32, 16, 8, 4, 2, 1):
        candidate = g.elt(code, g.constant(step, np.int32), "SUM")
        safe_code = g.elt(candidate, g.constant(126, np.int32), "MIN")
        boundary = g.gather(midpoint, safe_code)
        above = g.elt(scaled, boundary, "GREATER")
        tie_goes_up = g.elt(g.gather(tie, safe_code), g.constant(0, np.int32), "GREATER")
        equal = g.elt(g.elt(scaled, boundary, "EQUAL"), tie_goes_up, "AND")
        code = g.select(g.elt(above, equal, "OR"), safe_code, code)
    rounded = g.elt(g.gather(g.constant(magnitudes), code), scale, "PROD")
    signed = g.select(
        g.elt(values, g.constant(0, np.float32), "LESS"), g.unary(rounded, "NEG"), rounded
    )
    return g.reshape(signed, (-1, features))


def _unpack(graph, words, rows, columns):
    g = graph
    words = g.reshape(words, (-1, rows, columns // 4, 1))
    divisors = g.constant(np.array([1, 256, 65536, 16777216], np.int32).reshape(1, 1, 1, 4))
    base = g.constant(256, np.int32)
    shifted = g.elt(words, divisors, "FLOOR_DIV")
    high = g.elt(g.elt(shifted, base, "FLOOR_DIV"), base, "PROD")
    codes = g.elt(shifted, high, "SUB")
    lut = np.arange(256, dtype=np.uint8).view(E4M3).astype(np.float32)
    return g.gather(g.constant(lut), codes)


def _projection(graph, tokens, selected, layer, name, rows, columns):
    g = graph
    packed = np.empty((EXPERTS, rows, columns // 4), dtype="<i4")
    scales = np.empty((EXPERTS, rows // BLOCK_SIZE, columns // BLOCK_SIZE), dtype="<f4")
    for expert in range(EXPERTS):
        prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{name}_proj"
        block = BlockWeight(
            g.checkpoint, f"{prefix}.weight", f"{prefix}.weight_scale_inv", (rows, columns)
        )
        packed[expert] = block.values.view("<i4")
        scales[expert] = block.scales

    words = g.gather(g.constant(packed), selected)
    raw = _unpack(g, words, rows, columns)
    block_shape = (-1, rows // BLOCK_SIZE, BLOCK_SIZE, columns // BLOCK_SIZE, BLOCK_SIZE)
    raw = g.reshape(raw, block_shape)
    scale = g.reshape(
        g.gather(g.constant(scales), selected),
        (-1, rows // BLOCK_SIZE, 1, columns // BLOCK_SIZE, 1),
    )
    weights = g.reshape(g.elt(raw, scale, "PROD"), (-1, rows, columns))
    result = g.matmul(g.reshape(tokens, (-1, 1, columns)), weights, transpose_right=True)
    return g.reshape(result, (-1, rows))


def routed_experts(graph, hidden, selected, routing, layer):
    g = graph
    selected = g.reshape(selected, (-1,))
    copies = g.concat([g.reshape(hidden, (-1, 1, WIDTH))] * EXPERTS_PER_TOKEN, axis=1)
    tokens = _round_activations(g, copies, WIDTH)
    gate = g.bf16(_projection(g, tokens, selected, layer, "gate", EXPERT_WIDTH, WIDTH))
    up = g.bf16(_projection(g, tokens, selected, layer, "up", EXPERT_WIDTH, WIDTH))
    gated = g.round_bf16(g.elt(g.round_bf16(g.silu(gate)), g.f32(up), "PROD"))
    down = _projection(
        g, _round_activations(g, gated, EXPERT_WIDTH), selected, layer, "down", WIDTH, EXPERT_WIDTH
    )
    down = g.reshape(down, (-1, EXPERTS_PER_TOKEN, WIDTH))
    scaled = g.elt(
        g.round_bf16(down), g.reshape(g.f32(routing), (-1, EXPERTS_PER_TOKEN, 1)), "PROD"
    )
    return g.round_bf16(g.reduce(g.round_bf16(scaled), "SUM", 1))
