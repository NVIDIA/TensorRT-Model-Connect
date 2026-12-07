# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-token Gated DeltaNet update with FP32 recurrent state."""

import numpy as np

from .config import LINEAR_KEY_HEADS, LINEAR_TAPS, LINEAR_VALUE_HEADS, LINEAR_WIDTH, WIDTH


_K = LINEAR_KEY_HEADS * LINEAR_WIDTH
_V = LINEAR_VALUE_HEADS * LINEAR_WIDTH
CHANNELS = 2 * _K + _V


def _decay(g, activation, log_rate):
    zero, one = g.constant(0, np.float32), g.constant(1, np.float32)
    small = g.unary(g.unary(g.unary(activation, "ABS"), "NEG"), "EXP")
    sum_one = g.elt(one, small, "SUM")
    log_sum = g.unary(sum_one, "LOG")
    # Restore the lost low bits of small when the FP32 addition rounds it.
    rounded_small = g.elt(sum_one, one, "SUB")
    nonzero = g.elt(rounded_small, zero, "GREATER")
    divisor = g.select(nonzero, rounded_small, one)
    correction = g.select(nonzero, g.elt(log_sum, divisor, "DIV"), one)
    accurate_log = g.elt(small, correction, "PROD")
    log_term = g.select(g.elt(small, g.constant(0.0625, np.float32), "LESS"), accurate_log, log_sum)
    softplus = g.elt(g.elt(activation, zero, "MAX"), log_term, "SUM")
    cutoff = g.constant(-16.0, np.float32)
    safe_softplus = g.elt(softplus, g.constant(np.finfo(np.float32).tiny, np.float32), "MAX")
    log_softplus = g.select(
        g.elt(activation, cutoff, "LESS"), activation, g.unary(safe_softplus, "LOG")
    )
    exponent = g.elt(log_rate, log_softplus, "SUM")
    # exp(-exp(5)) already rounds to zero in FP32.
    capped = g.elt(exponent, g.constant(5.0, np.float32), "MIN")
    stable = g.unary(g.unary(g.unary(capped, "EXP"), "NEG"), "EXP")
    # The direct product preserves the operation order of the normal FP32 path.
    # Keep its exponential finite even for inputs that select the log-domain result.
    rate_limit = g.constant(80.0, np.float32)
    rate = g.unary(g.elt(log_rate, rate_limit, "MIN"), "EXP")
    direct = g.unary(g.unary(g.elt(rate, softplus, "PROD"), "NEG"), "EXP")
    wide = g.elt(g.elt(log_rate, rate_limit, "GREATER"), g.elt(activation, cutoff, "LESS"), "OR")
    return g.select(wide, stable, direct)


def gated_delta(graph, hidden, history, state, name, eps):
    g = graph
    heads, width = LINEAR_VALUE_HEADS, LINEAR_WIDTH

    def projection(short_name, rows, columns=WIDTH, values=hidden):
        return g.bf16(g.linear(values, f"{name}.{short_name}.weight", (rows, columns)))

    qkv = projection("in_proj_qkv", CHANNELS)
    window = g.concat([history, qkv], 0)
    kernel = g.reshape(
        g.f32(g.weight(f"{name}.conv1d.weight", (CHANNELS, 1, LINEAR_TAPS))),
        (CHANNELS, LINEAR_TAPS),
    )
    convolved = g.reduce(g.elt(g.f32(g.transpose(window, (1, 0))), kernel, "PROD"), "SUM", 1)
    activated = g.bf16(g.silu(g.bf16(convolved)))
    headmap = g.constant(
        np.repeat(np.arange(LINEAR_KEY_HEADS, dtype=np.int32), heads // LINEAR_KEY_HEADS)
    )

    def columns(start, end):
        return g.gather(activated, g.constant(np.arange(start, end, dtype=np.int32)))

    def normalized(start):
        vectors = g.reshape(columns(start, start + _K), (LINEAR_KEY_HEADS, width))
        # RMS(v, eps / width) / sqrt(width) is L2 normalization with sum epsilon.
        normed = g.rms(vectors, 1e-6 / width, 1, g.constant(width**-0.5, np.float32))
        return g.gather(normed, headmap)

    query = g.elt(normalized(0), g.constant(width**-0.5, np.float32), "PROD")
    key = normalized(_K)
    value = g.reshape(g.f32(columns(2 * _K, CHANNELS)), (heads, width))
    beta = g.f32(g.bf16(g.sigmoid(projection("in_proj_b", heads))))
    a = g.f32(projection("in_proj_a", heads))
    a = g.elt(a, g.reshape(g.f32(g.weight(f"{name}.dt_bias", (heads,))), (1, heads)), "SUM")
    log_rate = g.reshape(g.f32(g.weight(f"{name}.A_log", (heads,))), (1, heads))
    decay = _decay(g, a, log_rate)

    faded = g.elt(state, g.reshape(decay, (heads, 1, 1)), "PROD")
    key_row = g.reshape(key, (heads, 1, width))
    previous = g.reshape(g.matmul(key_row, faded), (heads, width))
    correction = g.elt(g.elt(value, previous, "SUB"), g.reshape(beta, (heads, 1)), "PROD")
    update = g.elt(
        g.reshape(key, (heads, width, 1)), g.reshape(correction, (heads, 1, width)), "PROD"
    )
    new_state = g.elt(faded, update, "SUM")
    read = g.reshape(g.matmul(g.reshape(query, (heads, 1, width)), new_state), (heads, width))
    gamma = g.reshape(g.f32(g.weight(f"{name}.norm.weight", (width,))), (1, width))
    normed = g.rms(g.bf16(read), eps, 1, gamma)
    z = g.reshape(projection("in_proj_z", _V), (heads, width))
    gated = g.bf16(g.elt(normed, g.sigmoid(z), "PROD"))
    output = projection("out_proj", WIDTH, _V, g.reshape(gated, (1, _V)))
    tail = g.gather(window, g.constant(np.arange(1, LINEAR_TAPS, dtype=np.int32)))
    return output, tail, new_state
