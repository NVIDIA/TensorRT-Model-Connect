# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLAP, T5, dual text projection and continuous GPT-2 conditioning graphs."""

import numpy as np
import tensorrt as trt


def clap(g, c, capacity=64, batch=2, debug=False):
    h, heads = c["hidden_size"], c["num_attention_heads"]
    p = "text_model"
    ids = g.n.add_input("input_ids", trt.int32, (batch, capacity))
    positions = g.n.add_input("position_ids", trt.int32, (batch, capacity))
    mask = g.mask(g.n.add_input("attention_mask", trt.float32, (batch, 1, 1, capacity)))
    x = g.n.add_gather(
        g.constant(g.weight(p + ".embeddings.word_embeddings.weight")), ids, 0
    ).get_output(0)
    pos = g.n.add_gather(
        g.constant(g.weight(p + ".embeddings.position_embeddings.weight")), positions, 0
    ).get_output(0)
    types = g.constant(g.weight(p + ".embeddings.token_type_embeddings.weight")[0][None, None])
    x = g.norm(g.add(g.add(x, pos), types), p + ".embeddings.LayerNorm", c["layer_norm_eps"])
    if debug:
        g.output(x, "clap_embedding")
    for i in range(c["num_hidden_layers"]):
        b = f"{p}.encoder.layer.{i}"
        q, k, v = [g.linear(x, b + ".attention.self." + name) for name in ("query", "key", "value")]
        y = g.attention(q, k, v, heads, heads, h // heads, mask)
        x = g.norm(
            g.add(x, g.linear(y, b + ".attention.output.dense")),
            b + ".attention.output.LayerNorm",
            c["layer_norm_eps"],
        )
        x = g.norm(
            g.add(x, g.linear(g.gelu(g.linear(x, b + ".intermediate.dense")), b + ".output.dense")),
            b + ".output.LayerNorm",
            c["layer_norm_eps"],
        )
        if debug:
            g.output(x, f"clap_{i}")
    pooled = g.slice(x, (0, 0, 0), (batch, 1, h))
    pooled = g.activate(g.linear(pooled, p + ".pooler.dense"), trt.ActivationType.TANH)
    projected = g.linear(
        g.relu(g.linear(pooled, "text_projection.linear1")), "text_projection.linear2"
    )
    squared = g.n.add_reduce(
        g.mul(projected, projected), trt.ReduceOperation.SUM, 4, True
    ).get_output(0)
    norm = g.unary(squared, trt.UnaryOperation.SQRT)
    projected, norm = g.cast(projected, trt.float32), g.cast(norm, trt.float32)
    norm = g.n.add_elementwise(
        norm, g.constant([[[1e-12]]], np.float32), trt.ElementWiseOperation.MAX
    ).get_output(0)
    g.output(g.div(projected, norm), "clap_embedding_output")


def relative_buckets(length, num_buckets, max_distance):
    relative = np.arange(length)[None, :] - np.arange(length)[:, None]
    half = num_buckets // 2
    small = half // 2
    distance = np.abs(relative)
    large = small + (
        np.log(np.maximum(distance, small) / small) / np.log(max_distance / small) * (half - small)
    ).astype(np.int64)
    bucket = np.where(distance < small, distance, np.minimum(large, half - 1))
    return (bucket + (relative > 0) * half).astype(np.int32)


def t5(g, c, capacity=64, batch=2, debug=False):
    ids = g.n.add_input("input_ids", trt.int32, (batch, capacity))
    mask = g.n.add_input("attention_mask", trt.float32, (batch, 1, 1, capacity))
    name = "shared.weight" if "shared.weight" in g.w else "encoder.embed_tokens.weight"
    x = g.n.add_gather(g.constant(g.weight(name)), ids, 0).get_output(0)
    bucket = relative_buckets(
        capacity, c["relative_attention_num_buckets"], c["relative_attention_max_distance"]
    )
    table = g.constant(
        g.weight("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
        np.float32,
    )
    bias = g.n.add_gather(table, g.constant(bucket, np.int32), 0).get_output(0)
    bias = g.reshape(g.transpose(bias, (2, 0, 1)), (1, c["num_heads"], capacity, capacity))
    mask = g.mask(g.add(mask, bias))
    for i in range(c["num_layers"]):
        p = f"encoder.block.{i}"
        y = g.rms(x, p + ".layer.0.layer_norm", c["layer_norm_epsilon"])
        q, k, v = [g.linear(y, p + ".layer.0.SelfAttention." + n, False) for n in ("q", "k", "v")]
        y = g.attention(q, k, v, c["num_heads"], c["num_heads"], c["d_kv"], mask, scale=1.0)
        x = g.add(x, g.linear(y, p + ".layer.0.SelfAttention.o", False))
        y = g.rms(x, p + ".layer.1.layer_norm", c["layer_norm_epsilon"])
        p = p + ".layer.1.DenseReluDense"
        y = g.mul(g.gelu_tanh(g.linear(y, p + ".wi_0", False)), g.linear(y, p + ".wi_1", False))
        x = g.add(x, g.linear(y, p + ".wo", False))
        if debug:
            g.output(x, f"t5_{i}")
    g.output(g.rms(x, "encoder.final_layer_norm", c["layer_norm_epsilon"]), "t5_embedding_output")


def projection(g, c, capacity=64, batch=2):
    a = g.input("clap_embedding", trt.float32, (batch, 1, c["text_encoder_dim"]))
    b = g.input("t5_embedding", trt.float32, (batch, capacity, c["text_encoder_1_dim"]))
    a = g.linear(a, "projection")
    b = g.linear(b, "projection_1")
    h = c["langauge_model_dim"]

    def special(name):
        return g.constant(np.broadcast_to(g.weight(name), (batch, 1, h)))

    x = g.cat(
        [
            special("sos_embed"),
            a,
            special("eos_embed"),
            special("sos_embed_1"),
            b,
            special("eos_embed_1"),
        ],
        1,
    )
    g.output(x, "projected_hidden")


def gpt2(g, c, capacity=80, batch=2, debug=False):
    h, heads = c["n_embd"], c["n_head"]
    x = g.input("inputs_embeds", trt.float32, (batch, capacity, h))
    mask = g.n.add_input("attention_mask", trt.float32, (batch, 1, 1, capacity))
    last = g.n.add_input("last_index", trt.int32, (1,))
    x = g.add(x, g.constant(g.weight("wpe.weight")[:capacity][None]))
    mask = g.add(
        mask,
        g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1), np.float32),
    )
    mask = g.mask(mask)

    def dense(value, name):
        weight = g.constant(g.weight(name + ".weight")[None])
        result = g.n.add_matrix_multiply(
            value, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.NONE
        ).get_output(0)
        return g.add(result, g.constant(g.weight(name + ".bias")[None, None]))

    for i in range(c["n_layer"]):
        p = f"h.{i}"
        y = g.norm(x, p + ".ln_1", c["layer_norm_epsilon"])
        packed = dense(y, p + ".attn.c_attn")
        q, k, v = [g.slice(packed, (0, 0, j * h), (batch, capacity, h)) for j in range(3)]
        x = g.add(
            x, dense(g.attention(q, k, v, heads, heads, h // heads, mask), p + ".attn.c_proj")
        )
        y = g.norm(x, p + ".ln_2", c["layer_norm_epsilon"])
        x = g.add(x, dense(g.gelu_tanh(dense(y, p + ".mlp.c_fc")), p + ".mlp.c_proj"))
        if debug:
            g.output(x, f"language_{i}")
    x = g.norm(x, "ln_f", c["layer_norm_epsilon"])
    g.output(g.n.add_gather(x, last, 1).get_output(0), "next_hidden")
