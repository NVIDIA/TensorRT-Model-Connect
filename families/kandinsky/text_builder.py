# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLIP prior text conditioning and XLM-R decoder text conditioning."""

import tensorrt as trt

from .graph import causal_mask, masked_keys


def _mark(graph, tensor, name):
    tensor.name = name
    graph.net.mark_output(tensor)


def _clip_transformer(graph, x, prefix, config, mask=None):
    heads = config["num_attention_heads"]
    epsilon = config["layer_norm_eps"]
    for index in range(config["num_hidden_layers"]):
        layer = f"{prefix}.encoder.layers.{index}"
        y = graph.norm(x, f"{layer}.layer_norm1", epsilon)
        attention = f"{layer}.self_attn"
        q = graph.linear(y, f"{attention}.q_proj")
        k = graph.linear(y, f"{attention}.k_proj")
        v = graph.linear(y, f"{attention}.v_proj")
        y = graph.attention(q, k, v, heads, mask)
        x = graph.add(x, graph.linear(y, f"{attention}.out_proj"))
        y = graph.norm(x, f"{layer}.layer_norm2", epsilon)
        y = graph.quick_gelu(graph.linear(y, f"{layer}.mlp.fc1"))
        x = graph.add(x, graph.linear(y, f"{layer}.mlp.fc2"))
    return x


def build_prior_text(graph, config):
    length = config["max_position_embeddings"]
    width = config["hidden_size"]
    ids = graph.net.add_input("input_ids", trt.int32, (1, length))
    eos = graph.net.add_input("eos_index", trt.int32, (1,))
    prefix = "text_model"
    embeddings = f"{prefix}.embeddings"
    x = graph.gather(graph.weight(f"{embeddings}.token_embedding.weight"), ids)
    positions = graph.weights[f"{embeddings}.position_embedding.weight"].reshape(1, length, width)
    x = graph.add(x, graph.constant(positions))
    x = _clip_transformer(graph, x, prefix, config, causal_mask(graph, length))
    x = graph.norm(x, f"{prefix}.final_layer_norm", config["layer_norm_eps"])
    rows = graph.reshape(x, (length, width))
    proj = graph.linear(graph.gather(rows, eos), "text_projection")
    _mark(graph, x, "hidden")
    _mark(graph, proj, "pooled")


def build_prior_zero_image(graph, config):
    # The prior's unconditional image embedding is the CLIP encoding of a
    # tensor of zeros, already in model pixel space.
    prefix = "vision_model"
    width = config["hidden_size"]
    table = graph.weights[f"{prefix}.embeddings.position_embedding.weight"]
    class_token = graph.weights[f"{prefix}.embeddings.class_embedding"].reshape(1, 1, width)
    side = config["image_size"]
    pixels = graph.net.add_input("pixel_values", trt.float32, (1, 3, side, side))
    patches = graph.conv(pixels, f"{prefix}.embeddings.patch_embedding", stride=config["patch_size"])
    x = graph.concatenate([graph.constant(class_token), graph.to_tokens(patches)], 1)
    x = graph.add(x, graph.constant(table[None]))
    x = graph.norm(x, f"{prefix}.pre_layrnorm", config["layer_norm_eps"])
    x = _clip_transformer(graph, x, prefix, config)
    pooled = graph.reshape(graph.crop(x, 1, 0, 1), (1, width))
    pooled = graph.norm(pooled, f"{prefix}.post_layernorm", config["layer_norm_eps"])
    _mark(graph, graph.linear(pooled, "visual_projection"), "pooled")


def build_decoder_text(graph, config, length):
    ids = graph.net.add_input("input_ids", trt.int32, (1, length))
    positions = graph.net.add_input("position_ids", trt.int32, (1, length))
    keep = graph.net.add_input("attention_mask", trt.float32, (1, length))
    prefix = "transformer.embeddings"
    words = graph.gather(graph.weight(f"{prefix}.word_embeddings.weight"), ids)
    pos = graph.gather(graph.weight(f"{prefix}.position_embeddings.weight"), positions)
    # Text-only inference uses the first (and only) token type.
    token_type = graph.constant(graph.weights[f"{prefix}.token_type_embeddings.weight"][None])
    epsilon = config["layer_norm_eps"]
    x = graph.norm(graph.add(graph.add(words, pos), token_type), f"{prefix}.LayerNorm", epsilon)
    mask = masked_keys(graph, keep)
    for index in range(config["num_hidden_layers"]):
        layer = f"transformer.encoder.layer.{index}"
        q = graph.linear(x, f"{layer}.attention.self.query")
        k = graph.linear(x, f"{layer}.attention.self.key")
        v = graph.linear(x, f"{layer}.attention.self.value")
        y = graph.attention(q, k, v, config["num_attention_heads"], mask)
        y = graph.linear(y, f"{layer}.attention.output.dense")
        x = graph.norm(graph.add(x, y), f"{layer}.attention.output.LayerNorm", epsilon)
        y = graph.gelu(graph.linear(x, f"{layer}.intermediate.dense"))
        y = graph.linear(y, f"{layer}.output.dense")
        x = graph.norm(graph.add(x, y), f"{layer}.output.LayerNorm", epsilon)

    keep_3d = graph.reshape(keep, (1, length, 1))
    numerator = graph.reduce(graph.mul(x, keep_3d), trt.ReduceOperation.SUM, 1)
    denominator = graph.reduce(keep_3d, trt.ReduceOperation.SUM, 1)
    pooled = graph.binary(numerator, denominator, trt.ElementWiseOperation.DIV)
    pooled = graph.reshape(pooled, (1, config["hidden_size"]))
    _mark(graph, x, "hidden")
    _mark(graph, graph.linear(pooled, "LinearTransformation"), "pooled")
