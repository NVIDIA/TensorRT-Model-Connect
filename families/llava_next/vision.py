# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Penultimate CLIP patch features with the LLaVA-NeXT projector."""

import numpy as np
import tensorrt as trt

from . import graph as g
from .config import IMAGE_SIZE, PATCH


def build_vision(checkpoint, cfg, verbose):
    logger, builder, net, options = g.network_builder(verbose)
    width, heads, intermediate = 1024, 16, 4096
    count = (IMAGE_SIZE // PATCH) ** 2
    pixels = net.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    prefix = "vision_tower.vision_model"

    def weight(name, shape, field="weight"):
        return checkpoint.tensor(f"{prefix}.{name}.{field}", shape)

    conv = net.add_convolution_nd(
        g.f16(net, pixels),
        width,
        (PATCH, PATCH),
        weight("embeddings.patch_embedding", (width, 3, PATCH, PATCH)),
    )
    conv.stride_nd = (PATCH, PATCH)
    patches = g.reshape(net, conv.get_output(0), (width, count), transpose=(1, 0))
    cls = checkpoint.tensor(f"{prefix}.embeddings.class_embedding", (width,))
    positions = weight("embeddings.position_embedding", (count + 1, width))
    hidden = g.add(
        net,
        g.join(net, [g.constant(net, cls, shape=(1, width)), patches], 0),
        g.constant(net, positions),
    )

    def norm(x, name):
        return g.layer_norm(
            net, x, weight(name, (width,)), weight(name, (width,), "bias"), cfg.vision_eps
        )

    def linear(x, name, inputs, outputs, *, dtype=trt.float16):
        return g.project(
            net, x, weight(name, (outputs, inputs)), weight(name, (outputs,), "bias"), output=dtype
        )

    hidden = norm(hidden, "pre_layrnorm")
    for layer in range(23):
        name = f"encoder.layers.{layer}"
        x = norm(hidden, f"{name}.layer_norm1")
        qkv = [
            g.reshape(
                net,
                linear(x, f"{name}.self_attn.{key}_proj", width, width),
                (count + 1, heads, width // heads),
                transpose=(1, 0, 2),
            )
            for key in ("q", "k", "v")
        ]
        attended = g.attention(net, *qkv, width // heads)
        rows = g.reshape(net, g.permute(net, attended, (1, 0, 2)), (count + 1, width))
        hidden = g.add(net, hidden, linear(rows, f"{name}.self_attn.out_proj", width, width))
        x = norm(hidden, f"{name}.layer_norm2")
        up = linear(x, f"{name}.mlp.fc1", width, intermediate, dtype=trt.float32)
        sigmoid = g.activate(
            net, g.mul(net, up, g.constant(net, [[1.702]], np.float32)), trt.ActivationType.SIGMOID
        )
        down = linear(g.mul(net, up, sigmoid), f"{name}.mlp.fc2", intermediate, width)
        hidden = g.add(net, hidden, down)

    hidden = net.add_slice(hidden, (1, 0), (count, width), (1, 1)).get_output(0)
    for index, in_dim in ((1, width), (2, cfg.hidden)):
        name = f"multi_modal_projector.linear_{index}"
        hidden = g.project(
            net,
            hidden,
            checkpoint.tensor(f"{name}.weight", (cfg.hidden, in_dim)),
            checkpoint.tensor(f"{name}.bias", (cfg.hidden,)),
            output=trt.float32,
        )
        if index == 1:
            hidden = g.activate(net, hidden, trt.ActivationType.GELU_ERF)
    features = g.f32(net, g.f16(net, hidden))
    features.name = "image_features"
    net.mark_output(features)
    return g.serialize(builder, net, options, "CLIP vision")
