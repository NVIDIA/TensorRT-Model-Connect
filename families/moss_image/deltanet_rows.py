# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chunked Gated DeltaNet mixer for the MOSS-Image Qwen3.5 text encoder.

Evaluates a chunk of ``S <= SOLVE_ROWS`` tokens in one launch with exact
equivalence to sequential token-by-token recurrence:

    S_t = exp(g_t) S_{t-1} + k_t u_t^T,
    u_t = beta_t (v_t - exp(g_t) S_{t-1}^T k_t),
    o_t = S_t^T q_t

The unit lower-triangular system ``(I + A) U = rhs`` is inverted in FP32 by
recursive 2x2 block inversion over a static ``SOLVE_ROWS`` padded buffer so
dynamic chunk lengths stay accurate without Neumann divergence.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import TEXT_CHUNK_SIZE

SOLVE_ROWS = TEXT_CHUNK_SIZE
_SOLVE_LEAF = 8


def _mm(g, a, b, *, transpose_a: bool = False, transpose_b: bool = False) -> trt.ITensor:
    op_a = trt.MatrixOperation.TRANSPOSE if transpose_a else trt.MatrixOperation.NONE
    op_b = trt.MatrixOperation.TRANSPOSE if transpose_b else trt.MatrixOperation.NONE
    return g.network.add_matrix_multiply(a, op_a, b, op_b).get_output(0)


def _block_rows(
    g, matrix: trt.ITensor, heads: int, blocks: int, size: int, pairs: np.ndarray
) -> trt.ITensor:
    split = g.reshape(matrix, (heads, blocks, size, blocks, size))
    mask = g.constant(pairs.astype(np.float32).reshape(1, blocks, 1, blocks, 1), trt.float32)
    selected = g.mul(split, mask)
    return g.network.add_reduce(
        selected, trt.ReduceOperation.SUM, 1 << 3, keep_dims=False
    ).get_output(0)


def _pair_half(
    g, tensor: trt.ITensor, heads: int, pairs: int, size: int, index: int
) -> trt.ITensor:
    grouped = g.reshape(tensor, (heads, pairs, 2, size, size))
    half = g.slice(grouped, (0, 0, index, 0, 0), (heads, pairs, 1, size, size))
    return g.reshape(half, (heads, pairs, size, size))


def _inverse_unit_lower(g, lower: trt.ITensor, heads: int, size: int) -> trt.ITensor:
    """Invert a static ``[heads, size, size]`` unit lower-triangular FP32 matrix."""
    leaf = min(_SOLVE_LEAF, size)
    if size % leaf or (size // leaf) & (size // leaf - 1):
        raise ValueError("triangular solve size must be a power-of-two multiple of leaf")
    blocks = size // leaf
    diagonal = _block_rows(g, lower, heads, blocks, leaf, np.eye(blocks))
    identity = g.constant(np.eye(leaf, dtype=np.float32)[None, None], trt.float32)
    nilpotent = g.sub(identity, diagonal)
    inverse = g.add(identity, nilpotent)
    power = nilpotent
    for _ in range(max(0, math.ceil(math.log2(leaf)) - 1)):
        power = _mm(g, power, power)
        inverse = _mm(g, inverse, g.add(identity, power))
    width = leaf
    while blocks > 1:
        pairs = blocks // 2
        below = np.zeros((blocks, blocks), dtype=np.float32)
        below[np.arange(1, blocks, 2), np.arange(0, blocks, 2)] = 1.0
        lower_left = _pair_half(
            g, _block_rows(g, lower, heads, blocks, width, below), heads, pairs, width, 1
        )
        upper = _pair_half(g, inverse, heads, pairs, width, 0)
        bottom_right = _pair_half(g, inverse, heads, pairs, width, 1)
        corner = g.unary(_mm(g, _mm(g, bottom_right, lower_left), upper), trt.UnaryOperation.NEG)
        zeros = g.constant(np.zeros((heads, pairs, width, width), dtype=np.float32), trt.float32)
        top = g.concat((upper, zeros), axis=3)
        bottom = g.concat((corner, bottom_right), axis=3)
        inverse = g.concat((top, bottom), axis=2)
        blocks, width = pairs, width * 2
    return g.reshape(inverse, (heads, size, size))


def _strict_interval_indicator() -> np.ndarray:
    """``M[k, i, j] == 1`` iff ``j < k <= i`` for interval sums without prefix subtraction."""
    k = np.arange(SOLVE_ROWS)[:, None, None]
    i = np.arange(SOLVE_ROWS)[None, :, None]
    j = np.arange(SOLVE_ROWS)[None, None, :]
    return ((j < k) & (k <= i)).astype(np.float32)


def add_chunked_delta_rule(
    g,
    *,
    q: trt.ITensor,
    k: trt.ITensor,
    v: trt.ITensor,
    decay_g: trt.ITensor,
    beta: trt.ITensor,
    state: trt.ITensor,
    num_heads: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Run FP32 gated delta rule over one chunk ``S <= SOLVE_ROWS``.

    ``q``/``k``/``v`` are ``[H, S, D]`` (``q`` pre-scaled by ``1/sqrt(D)``),
    ``decay_g``/``beta`` are ``[H, S]``, ``state`` is ``[H, D, D]``.
    """
    rows = g.dim_size(decay_g, 1)
    axis = g.constant(np.array(1, dtype=np.int32), trt.int32)
    gamma = g.network.add_cumulative(
        decay_g, axis, trt.CumulativeOperation.SUM, False, False
    ).get_output(0)
    gamma_rows = g.reshape(gamma, (0, 0, 1))  # [H, S, 1]

    # Form interval sums sum_{k=j+1}^{i} g[k] directly without subtracting prefix sums.
    interval_full = g.constant(_strict_interval_indicator(), trt.float32)
    interval_cube = g.dynamic_slice(interval_full, (0, 0, 0), (rows, rows, rows))
    rows_sq = g.mul(rows, rows)
    interval_mat = g.dynamic_reshape(interval_cube, (rows, rows_sq))
    diff_flat = _mm(g, decay_g, interval_mat)
    diff = g.dynamic_reshape(diff_flat, (num_heads, rows, rows))
    diff = g.minimum(diff, g.constant(np.zeros((1, 1, 1), np.float32), trt.float32))
    decay = g.unary(diff, trt.UnaryOperation.EXP)

    def tril_mask(offset: int) -> trt.ITensor:
        full = np.tril(np.ones((SOLVE_ROWS, SOLVE_ROWS), np.float32), offset)[None]
        return g.dynamic_slice(g.constant(full, trt.float32), (0, 0, 0), (1, rows, rows))

    decay_strict = g.mul(decay, tril_mask(-1))
    decay_inclusive = g.mul(decay, tril_mask(0))

    beta_rows = g.reshape(beta, (0, 0, 1))  # [H, S, 1]
    a_matrix = g.mul(g.mul(beta_rows, decay_strict), _mm(g, k, k, transpose_b=True))
    padded = g.network.add_slice(
        a_matrix, (0, 0, 0), (num_heads, SOLVE_ROWS, SOLVE_ROWS), (1, 1, 1)
    )
    padded.mode = trt.SampleMode.FILL
    padded.set_input(4, g.constant(np.array(0.0, dtype=np.float32), trt.float32))
    lower = g.add(
        g.constant(np.eye(SOLVE_ROWS, dtype=np.float32)[None], trt.float32), padded.get_output(0)
    )
    inverse = g.dynamic_slice(
        _inverse_unit_lower(g, lower, num_heads, SOLVE_ROWS), (0, 0, 0), (num_heads, rows, rows)
    )

    gamma_exp = g.unary(gamma_rows, trt.UnaryOperation.EXP)
    history = _mm(g, k, state)  # [H, S, D]
    rhs = g.sub(g.mul(beta_rows, v), g.mul(g.mul(beta_rows, gamma_exp), history))
    updates = _mm(g, inverse, rhs)

    scores = g.mul(decay_inclusive, _mm(g, q, k, transpose_b=True))
    outputs = g.add(g.mul(gamma_exp, _mm(g, q, state)), _mm(g, scores, updates))

    one_i64 = g.constant(np.array([1], dtype=np.int64), trt.int64)
    zero_i64 = g.constant(np.array([0], dtype=np.int64), trt.int64)
    last = g.sub(rows, one_i64)
    total = g.dynamic_slice(gamma, (zero_i64, last), (num_heads, 1))  # [H, 1]
    # Last row of diff is sum_{k=j+1}^{rows-1} g[k] directly without subtracting prefix sums.
    tail_row = g.dynamic_slice(diff, (zero_i64, last, zero_i64), (num_heads, 1, rows))
    tail = g.unary(g.transpose(tail_row, (0, 2, 1)), trt.UnaryOperation.EXP)
    carried = g.mul(g.unary(g.reshape(total, (0, 1, 1)), trt.UnaryOperation.EXP), state)
    final_state = g.add(carried, _mm(g, g.mul(k, tail), updates, transpose_a=True))
    return outputs, final_state


def add_short_conv_rows(
    g,
    *,
    inputs: trt.ITensor,
    conv_state: trt.ITensor,
    weight: trt.ITensor,
    channels: int,
    kernel: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Causal depthwise conv over ``inputs [S, C]`` with ``conv_state [C, kernel]`` in FP32."""
    target = inputs.dtype
    inputs_f32 = g.cast(inputs, trt.float32)
    state_f32 = g.cast(conv_state, trt.float32)
    taps = g.transpose(g.cast(weight, trt.float32), (1, 0))  # [kernel, C]
    rows = g.dim_size(inputs_f32, 0)
    if kernel > 1:
        history = g.transpose(state_f32, (1, 0))  # [kernel, C]
        past = g.slice(history, (1, 0), (kernel - 1, channels))
        window = g.concat((past, inputs_f32), axis=0)
    else:
        window = inputs_f32
    total = None
    for tap in range(kernel):
        tap_weight = g.slice(taps, (tap, 0), (1, channels))
        shifted = g.dynamic_slice(window, (tap, 0), (rows, channels))
        term = g.mul(shifted, tap_weight)
        total = term if total is None else g.add(total, term)
    one_i64 = g.constant(np.array([1], dtype=np.int64), trt.int64)
    zero_i64 = g.constant(np.array([0], dtype=np.int64), trt.int64)
    last = g.sub(rows, one_i64)
    next_history = g.dynamic_slice(window, (last, zero_i64), (kernel, channels))
    return g.cast(total, target), g.transpose(next_history, (1, 0))
