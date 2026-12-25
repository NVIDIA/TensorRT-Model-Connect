# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kyutai's single-frame causal decoder with a right-aligned KV window."""

import numpy as np

from .config import CODEBOOK_SIZE, CODEBOOKS, TEXT_LAYERS, TEXT_WIDTH, TEXT_WINDOW, VOCAB_SIZE

HEADS = 32
HEAD_DIM = 64
FFN = 5632
EMBEDDINGS = VOCAB_SIZE + CODEBOOKS * (CODEBOOK_SIZE + 1) + 1


def decoder_weights():
    result = {
        "model.embed_tokens.embed_tokens.weight": (EMBEDDINGS, TEXT_WIDTH),
        "lm_head.weight": (VOCAB_SIZE, TEXT_WIDTH),
        "model.norm.weight": (TEXT_WIDTH,),
    }
    for idx in range(TEXT_LAYERS):
        prefix = f"model.layers.{idx}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            result[prefix + name + ".weight"] = (TEXT_WIDTH,)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            result[prefix + f"self_attn.{name}.linear.weight"] = (TEXT_WIDTH, TEXT_WIDTH)
        result[prefix + "mlp.fc1.weight"] = (2 * FFN, TEXT_WIDTH)
        result[prefix + "mlp.fc2.weight"] = (TEXT_WIDTH, FFN)
    return result


def cache_mask(graph, position, window):
    lags = graph.constant(np.arange(window - 1, -1, -1, dtype=np.int32))
    outside_request = graph.op(lags, position, "GREATER")
    mask = graph.net.add_select(
        outside_request,
        graph.constant(np.full((window,), -np.inf, dtype=np.float32)),
        graph.constant(np.zeros((window,), dtype=np.float32)),
    ).get_output(0)
    return graph.reshape(mask, (1, 1, window))


def append_cache(graph, old, current):
    saved, width = old.shape
    joined = graph.concat([old, current], axis=0)
    return joined, graph.slice(joined, (1, 0), (saved, width))


def build_decoder(weights, frames, verbose, precision="fp32", quant=None):
    import tensorrt as trt

    from .graph import WORK_TYPES, compile_plan, rotary_tables

    def configure(graph):
        net = graph.net
        window = min(TEXT_WINDOW, frames)
        saved = window - 1
        position = net.add_input("position", trt.int32, (1,))
        ids = net.add_input("ids", trt.int32, (CODEBOOKS + 1,))
        past = net.add_input("past", trt.float32, (TEXT_LAYERS * 2, saved, TEXT_WIDTH))

        cos_values, sin_values = rotary_tables(frames, HEAD_DIM, 100_000.0)
        cos, sin = [graph.reshape(graph.gather(graph.constant(values), position), (1, 1, HEAD_DIM))
                    for values in (cos_values, sin_values)]
        mask = cache_mask(graph, position, window)

        table = graph.work_constant(weights["model.embed_tokens.embed_tokens.weight"])
        hidden = graph.sum(graph.cast(graph.gather(table, ids), trt.float32), axis=0, keep=True)
        present = []
        for idx in range(TEXT_LAYERS):
            base = f"model.layers.{idx}"
            normalized = graph.rms_norm(hidden, base + ".input_layernorm", 1e-8)
            projection = [graph.linear(normalized, base + f".self_attn.{key}_proj.linear")
                          for key in ("q", "k", "v")]
            q, k, v = [graph.reshape(part, (HEADS, 1, HEAD_DIM)) for part in projection]
            query = graph.rotary(q, cos, sin)
            cache_parts = []
            for offset, current in enumerate((graph.rotary(k, cos, sin), v)):
                old = graph.reshape(
                    graph.slice(past, (2 * idx + offset, 0, 0), (1, saved, TEXT_WIDTH)),
                    (saved, TEXT_WIDTH),
                )
                joined, shifted = append_cache(graph, old, graph.reshape(current, (1, TEXT_WIDTH)))
                present.append(graph.reshape(shifted, (1, saved, TEXT_WIDTH)))
                heads = graph.reshape(graph.reshape(joined, (window, HEADS, HEAD_DIM)),
                                      (HEADS, window, HEAD_DIM), (1, 0, 2))
                cache_parts.append(heads)
            keys, values = cache_parts
            attended = graph.attention(query, keys, values, mask)
            hidden = graph.op(hidden, graph.linear(graph.reshape(attended, (1, TEXT_WIDTH)),
                                                   base + ".self_attn.o_proj.linear"), "SUM")
            normalized = graph.rms_norm(hidden, base + ".post_attention_layernorm", 1e-8)
            expanded = graph.linear(normalized, base + ".mlp.fc1")
            gate = graph.slice(expanded, (0, 0), (1, FFN))
            up = graph.slice(expanded, (0, FFN), (1, FFN))
            silu = graph.op(gate, graph.activate(gate, "SIGMOID"), "PROD")
            hidden = graph.op(hidden, graph.linear(graph.op(silu, up, "PROD"), base + ".mlp.fc2"), "SUM")

        normalized = graph.rms_norm(hidden, "model.norm", 1e-8)
        graph.output("logits", graph.linear(normalized, "lm_head"))
        graph.output("present", graph.concat(present, axis=0))

    return compile_plan(weights, verbose, configure, WORK_TYPES[precision], quant)
