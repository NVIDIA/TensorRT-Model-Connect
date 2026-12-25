# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kandinsky 2.1 prior transformer and timestep embeddings."""

import numpy as np
import tensorrt as trt

from .graph import causal_mask, masked_keys


def time_embedding(graph, time, width):
    # The FP32 timestep input keeps the sinusoid phases in FP32 in both work types.
    frequencies = np.exp(-np.log(10000.0) * np.arange(width // 2) / (width // 2))
    phases = graph.mul(time, graph.constant(frequencies[None], np.float32))
    cosine = graph.net.add_unary(phases, trt.UnaryOperation.COS).get_output(0)
    sine = graph.net.add_unary(phases, trt.UnaryOperation.SIN).get_output(0)
    features = graph.cast(graph.concatenate([cosine, sine], 1), graph.dtype)
    hidden = graph.silu(graph.linear(features, "time_embedding.linear_1"))
    return graph.linear(hidden, "time_embedding.linear_2")


def build_prior(graph, config):
    embedding_dim = config["embedding_dim"]
    heads = config["num_attention_heads"]
    width = heads * config["attention_head_dim"]
    length = config["num_embeddings"]
    tokens = length + config["additional_embeddings"]

    latent = graph.net.add_input("sample", trt.float32, (1, embedding_dim))
    timestep = graph.net.add_input("timestep", trt.float32, (1, 1))
    pooled = graph.net.add_input("pooled", trt.float32, (1, embedding_dim))
    hidden = graph.net.add_input("hidden", trt.float32, (1, length, embedding_dim))
    keep = graph.net.add_input("attention_mask", trt.float32, (1, length))
    extra_keep = graph.constant(np.ones((1, config["additional_embeddings"])))
    mask = masked_keys(graph, graph.concatenate([keep, extra_keep], 1))
    mask = graph.add(mask, causal_mask(graph, tokens))

    text = graph.linear(hidden, "encoder_hidden_states_proj")
    text_pooled = graph.linear(pooled, "embedding_proj")
    time = time_embedding(graph, timestep, width)
    image = graph.linear(latent, "proj_in")
    extra = [graph.reshape(element, (1, 1, width)) for element in (text_pooled, time, image)]
    x = graph.concatenate([text, *extra, graph.weight("prd_embedding")], 1)
    x = graph.add(x, graph.weight("positional_embedding"))
    for index in range(config["num_layers"]):
        layer = f"transformer_blocks.{index}"
        y = graph.norm(x, f"{layer}.norm1")
        q = graph.linear(y, f"{layer}.attn1.to_q")
        k = graph.linear(y, f"{layer}.attn1.to_k")
        v = graph.linear(y, f"{layer}.attn1.to_v")
        y = graph.attention(q, k, v, heads, mask)
        x = graph.add(x, graph.linear(y, f"{layer}.attn1.to_out.0"))
        y = graph.norm(x, f"{layer}.norm3")
        y = graph.gelu(graph.linear(y, f"{layer}.ff.net.0.proj"))
        x = graph.add(x, graph.linear(y, f"{layer}.ff.net.2"))

    x = graph.norm(x, "norm_out")
    x = graph.reshape(graph.crop(x, 1, tokens - 1, 1), (1, width))
    output = graph.linear(x, "proj_to_clip_embeddings")
    output.name = "prediction"
    graph.net.mark_output(output)
