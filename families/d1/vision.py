# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 NaFlex tower, 2x2 pixel unshuffle and multimodal projector for one image crop.

The runtime passes the crop's normalized patches, the position table resampled to the crop's
grid, and the patch order of the pixel unshuffle; the engine returns the crop's image features.
A crop is never padded, so attention needs no mask.
"""

import tensorrt as trt

from .graph import Graph

TOWER = "model.vision_tower.vision_model."
PROJECTOR = "model.multi_modal_projector."


def vision_network(network, weights, vision):
    g = Graph(network, weights)
    width = vision["hidden_size"]
    heads = vision["num_attention_heads"]
    head_dim = width // heads
    eps = vision["layer_norm_eps"]
    patch_values = vision["num_channels"] * vision["patch_size"] ** 2
    patches = network.add_input("patches", trt.float32, (-1, patch_values))
    positions = network.add_input("positions", trt.bfloat16, (-1, width))
    order = network.add_input("unshuffle", trt.int32, (-1,))

    def heads_first(x):
        return g.permute(g.reshape(x, (1, -1, heads, head_dim)), (0, 2, 1, 3))

    x = g.linear(g.cast(patches, trt.bfloat16), TOWER + "embeddings.patch_embedding")
    x = g.add(x, positions)
    for index in range(vision["num_hidden_layers"]):
        p = f"{TOWER}encoder.layers.{index}."
        h = g.layer_norm(x, p + "layer_norm1", eps)
        q = heads_first(g.linear(h, p + "self_attn.q_proj"))
        k = heads_first(g.linear(h, p + "self_attn.k_proj"))
        v = heads_first(g.linear(h, p + "self_attn.v_proj"))
        attended = g.attention(q, k, v, head_dim**-0.5, causal=False)
        attended = g.reshape(g.permute(attended, (0, 2, 1, 3)), (-1, width))
        x = g.add(x, g.linear(attended, p + "self_attn.out_proj"))
        h = g.layer_norm(x, p + "layer_norm2", eps)
        h = g.gelu(g.linear(h, p + "mlp.fc1"), trt.ActivationType.GELU_TANH)
        x = g.add(x, g.linear(h, p + "mlp.fc2"))
    x = g.layer_norm(x, TOWER + "post_layernorm", eps)
    merged = g.reshape(g.gather(x, order, 0), (-1, 4 * width))
    y = g.gelu(g.linear(merged, PROJECTOR + "linear_1"), trt.ActivationType.GELU_ERF)
    y = g.linear(y, PROJECTOR + "linear_2")
    y.name = "image_features"
    network.mark_output(y)
    return g
