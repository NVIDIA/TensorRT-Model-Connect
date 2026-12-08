# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack the host PLE table and evaluate the selected-row injection stage."""

import numpy as np

from .config import (
    CHANNELS,
    PLE_ALIGNMENT,
    PLE_HEADS,
    PLE_LAYER,
    PLE_NGRAM,
    PLE_SHARDS,
    PLE_TAPS,
    STREAMS,
    WIDTH,
)
from .fp8 import E4M3
from .weights import NgramTable, checked_fp8_bytes


TABLE = f"model.language_model.layers.{PLE_LAYER}.ple"
HISTORY = (PLE_TAPS - 1) * PLE_NGRAM
HEADS = (PLE_NGRAM - 1) * PLE_HEADS


def write_lexical_table(checkpoint, writer):
    prefix = f"{TABLE}.ple_embedding"
    integer = np.dtype("<i8")
    multipliers = checkpoint.tensor(f"{prefix}.layer_multipliers", integer, (PLE_NGRAM,))
    offsets = checkpoint.tensor(f"{prefix}.ngram_heads_offsets", integer, (HEADS,))
    sizes = checkpoint.tensor(f"{prefix}.ngram_heads_vocab_sizes", integer, (HEADS,))

    end = 0
    for offset, size in zip(offsets.tolist(), sizes.tolist(), strict=True):
        if offset != end or size <= 0:
            raise ValueError("Invalid contiguous n-gram head ranges")
        end = offset + size
    rows = ((end + PLE_ALIGNMENT - 1) // PLE_ALIGNMENT) * PLE_ALIGNMENT
    table = NgramTable(checkpoint, f"{prefix}.ngram_embedding", PLE_SHARDS, rows, WIDTH // HEADS)
    with writer.open_section("ngram_e4m3.bin") as section:
        for shard in table.shards:
            for start in range(0, len(shard), 32768):
                values = checked_fp8_bytes(shard[start : start + 32768], "n-gram embedding shard")
                section.write(memoryview(values))
    writer.add_json(
        "ngram_layout.json",
        {
            "table_rows": rows,
            "scale": float(table.scale),
            "layer_multipliers": multipliers.tolist(),
            "ngram_heads_offsets": offsets.tolist(),
            "ngram_heads_vocab_sizes": sizes.tolist(),
        },
    )
    return float(table.scale)


def inject_lexical(g, hyper, words, history, scale, eps):
    lut = np.arange(256, dtype=np.uint8).view(E4M3).astype(np.float32) * np.float32(scale)
    decoded = g.bf16(g.reshape(g.gather(g.constant(lut), words), (1, WIDTH)))

    def normalize(values, name):
        gamma = g.reshape(g.f32(g.weight(f"{TABLE}.{name}.weight", (CHANNELS,))), (STREAMS, WIDTH))
        gamma = g.elt(gamma, g.constant(1.0, np.float32), "SUM")
        return g.bf16(g.rms(g.reshape(values, (STREAMS, WIDTH)), eps, 1, gamma))

    key = g.bf16(g.linear(decoded, f"{TABLE}.key_proj.weight", (CHANNELS, WIDTH)))
    value = g.bf16(g.linear(decoded, f"{TABLE}.value_proj.weight", (WIDTH, WIDTH)))
    dot = g.reduce(
        g.round_bf16(
            g.elt(g.f32(normalize(key, "norm_key")), g.f32(normalize(hyper, "norm_query")), "PROD")
        ),
        "SUM",
        1,
        keepdims=True,
    )
    dot = g.round_bf16(g.elt(g.round_bf16(dot), g.constant(WIDTH**-0.5, np.float32), "PROD"))
    magnitude = g.unary(g.elt(g.unary(dot, "ABS"), g.constant(1e-6, np.float32), "MAX"), "SQRT")
    gate = g.elt(magnitude, g.unary(dot, "SIGN"), "PROD")
    gated = g.bf16(g.elt(g.round_bf16(g.sigmoid(gate)), g.f32(value), "PROD"))
    normalized = g.reshape(normalize(gated, "norm_conv"), (1, CHANNELS))
    sequence = g.concat([history, normalized], 0)
    taps = g.gather(sequence, g.constant(np.arange(0, HISTORY + 1, PLE_NGRAM, dtype=np.int32)))
    weight = g.f32(g.weight(f"{TABLE}.conv1d.weight", (CHANNELS, 1, PLE_TAPS)))
    convolution = g.reduce(
        g.elt(g.f32(g.transpose(taps, (1, 0))), g.reshape(weight, (CHANNELS, PLE_TAPS)), "PROD"),
        "SUM",
        1,
        keepdims=True,
    )
    z = g.reshape(g.silu(g.bf16(convolution)), (1, CHANNELS))
    result = g.elt(g.reshape(g.f32(gated), (1, CHANNELS)), z, "SUM")
    output = g.bf16(g.elt(g.f32(hyper), result, "SUM"))
    return output, g.gather(sequence, g.constant(np.arange(1, HISTORY + 1, dtype=np.int32)))
