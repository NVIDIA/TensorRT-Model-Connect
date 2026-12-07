# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Framewise 2D rotary vision transformer and paired-frame resampler."""

import numpy as np
import tensorrt as trt

from .graph import write_plan


def _linear(graph, weights, name, value, *, bias=True):
    return graph.linear(value, weights[name + ".weight"], weights[name + ".bias"] if bias else None)


def _norm(graph, weights, name, value, eps):
    return graph.layer_norm(value, weights[name + ".weight"], weights[name + ".bias"], eps)


def _resampler_mlp(graph, weights, prefix, value):
    activated = _linear(graph, weights, prefix + ".0", value)
    wide = graph.cast(activated, trt.float32)
    gelu = graph.network.add_activation(wide, trt.ActivationType.GELU_ERF).get_output(0)
    projected = _linear(graph, weights, prefix + ".2", graph.cast(gelu, trt.bfloat16))
    return _norm(graph, weights, prefix + ".3", projected, 1e-6)


def _vision_attention(graph, weights, name, hidden, config, cosine, sine):
    width, heads = config.width, config.heads
    dim = width // heads
    qkv = _linear(graph, weights, name + ".qkv", hidden)
    indices = graph.constant(np.roll(np.arange(dim, dtype=np.int32), dim // 2))
    signs = graph.constant(
        np.repeat(np.array([-1, 1], dtype=np.float32), dim // 2).reshape(1, 1, 1, dim)
    )

    def part(index):
        columns = graph.constant(np.arange(index * width, (index + 1) * width, dtype=np.int32))
        projected = graph.gather(qkv, columns, 1)
        return graph.transpose(graph.reshape(projected, (1, -1, heads, dim)), (0, 2, 1, 3))

    def rotate(value):
        wide = graph.cast(value, trt.float32)
        rotated = graph.mul(graph.gather(wide, indices, 3), signs)
        return graph.cast(
            graph.add(graph.mul(wide, cosine), graph.mul(rotated, sine)), trt.bfloat16
        )

    query, key, value = rotate(part(0)), rotate(part(1)), part(2)
    scores = graph.projection(query, key, transpose_rhs=True)
    scaled = graph.mul(scores, graph.scalar(dim**-0.5, 4))
    probabilities = graph.cast(graph.softmax(scaled, 3), trt.bfloat16)
    context = graph.projection(probabilities, value, transpose_rhs=False)
    rows = graph.reshape(
        graph.transpose(graph.cast(context, trt.bfloat16), (0, 2, 1, 3)), (-1, width)
    )
    return _linear(graph, weights, name + ".proj", rows)


def write_vision(writer, weights, config, max_patches, *, verbose):
    vision = config.vision
    width, dim = vision.width, vision.width // vision.heads
    resampler = "model.resampler_model"

    def frame(graph, builder, options):
        net = graph.network
        profile = builder.create_optimization_profile()

        def input_tensor(name, dtype, row_width):
            tensor = net.add_input(name, dtype, (-1, row_width))
            tensor.set_dimension_name(0, "patch_rows")
            profile.set_shape(name, (16, row_width), (256, row_width), (max_patches, row_width))
            return tensor

        patches = input_tensor("patches", trt.bfloat16, vision.patch_values)
        phases = input_tensor("phases", trt.float32, dim)
        phases = graph.reshape(phases, (1, 1, -1, dim))
        cosine = graph.unary(phases, trt.UnaryOperation.COS)
        sine = graph.unary(phases, trt.UnaryOperation.SIN)
        hidden = _linear(graph, weights, "vision_model.patch_embed.proj", patches, bias=False)
        for layer in range(vision.depth):
            prefix = f"vision_model.blocks.{layer}"
            normal = _norm(graph, weights, prefix + ".norm1", hidden, 1e-6)
            context = _vision_attention(
                graph, weights, prefix + ".attn", normal, vision, cosine, sine
            )
            hidden = graph.add(hidden, context)
            normal = _norm(graph, weights, prefix + ".norm2", hidden, 1e-6)
            wide = graph.cast(_linear(graph, weights, prefix + ".mlp.fc1", normal), trt.float32)
            sigmoid_input = graph.mul(wide, graph.scalar(1.702, 2))
            sigmoid = net.add_activation(sigmoid_input, trt.ActivationType.SIGMOID).get_output(0)
            gelu = graph.cast(graph.mul(wide, sigmoid), trt.bfloat16)
            hidden = graph.add(hidden, _linear(graph, weights, prefix + ".mlp.fc2", gelu))
        normal = _norm(graph, weights, "vision_model.ln", hidden, 1e-6)
        spatial = _resampler_mlp(
            graph, weights, resampler + ".spatial_linear", graph.reshape(normal, (-1, 4 * width))
        )
        graph.output(spatial, "spatial")
        options.add_optimization_profile(profile)

    def merge(graph, builder, options):
        profile = builder.create_optimization_profile()
        merged_width = 4 * width
        frames = []
        for name in ("first", "second"):
            tensor = graph.network.add_input(name, trt.bfloat16, (-1, merged_width))
            tensor.set_dimension_name(0, "spatial_rows")
            profile.set_shape(
                name, (4, merged_width), (64, merged_width), (max_patches // 4, merged_width)
            )
            frames.append(tensor)
        joined = graph.concat(frames, 1)
        projected = _resampler_mlp(graph, weights, resampler + ".temporal_linear", joined)
        embeddings = _linear(graph, weights, resampler + ".mlp", projected)
        output = graph.rms_norm(
            embeddings, weights[resampler + ".after_norm.weight"], config.text.norm_eps
        )
        graph.output(output, "embeddings")
        options.add_optimization_profile(profile)

    write_plan(writer, "vision.plan", frame, verbose=verbose)
    write_plan(writer, "resampler.plan", merge, verbose=verbose)
