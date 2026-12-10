# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SigLIP patch embeddings, encoder and DeepSeek-VL aligner."""

import tensorrt as trt

from .graph import Graph, create_network, serialize


def _encoder_layer(graph, hidden, vision, index):
    prefix = f"encoder.layers.{index}."
    width = vision["hidden_size"]
    heads = vision["num_attention_heads"]
    head_dim = width // heads
    epsilon = vision["layer_norm_eps"]
    normalized = graph.norm(hidden, prefix + "layer_norm1", epsilon, centered=True)
    projections = []
    for component in ("q_proj", "k_proj", "v_proj"):
        projected = graph.linear(normalized, prefix + "self_attn." + component, bias=True)
        heads_first = graph.transpose(graph.reshape(projected, (0, heads, head_dim)), (1, 0, 2))
        projections.append(heads_first)
    context = graph.attention(*projections, head_dim ** -0.5)
    context = graph.reshape(graph.transpose(context, (1, 0, 2)), (-1, width))
    hidden = graph.add(hidden, graph.linear(context, prefix + "self_attn.out_proj", bias=True))
    normalized = graph.norm(hidden, prefix + "layer_norm2", epsilon, centered=True)
    activated = graph.gelu(graph.linear(normalized, prefix + "mlp.fc1", bias=True))
    return graph.add(hidden, graph.linear(activated, prefix + "mlp.fc2", bias=True))


def build_vision_engine(config, weights, *, verbose=False):
    vision = config.vision
    size, patch = vision["image_size"], vision["patch_size"]
    width = vision["hidden_size"]
    side = size // patch
    logger, builder, network, settings = create_network(verbose)
    graph = Graph(network, weights)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))

    # A stride-patch convolution is a linear projection of C/H/W patch vectors.
    patches = graph.reshape(pixels, (3, side, patch, side, patch))
    patches = graph.transpose(patches, (1, 3, 0, 2, 4))
    patches = graph.reshape(patches, (side * side, 3 * patch * patch))
    weights = graph.reshape(graph.weight("embeddings.patch_embedding.weight"), (width, 3 * patch * patch))
    projected = network.add_matrix_multiply(
        patches, trt.MatrixOperation.NONE, weights, trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    bias = graph.reshape(graph.weight("embeddings.patch_embedding.bias"), (1, width))
    hidden = graph.add(graph.add(projected, bias), graph.weight("embeddings.position_embedding.weight"))

    for index in range(vision["num_hidden_layers"]):
        hidden = _encoder_layer(graph, hidden, vision, index)
    hidden = graph.norm(hidden, "post_layernorm", vision["layer_norm_eps"], centered=True)
    hidden = graph.gelu(graph.linear(hidden, "aligner.linear1", bias=True))
    graph.mark(graph.linear(hidden, "aligner.linear2", bias=True), "image_features")
    return serialize(builder, network, settings)
