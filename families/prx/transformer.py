# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PRX image-only transformer blocks with fixed text keys and values."""

import numpy as np
import tensorrt as trt

from .config import LATENT_CHANNELS, PATCH_SIZE, TEXT_WIDTH


def image_rotary_tables(rows, columns, axes, theta):
    rid, cid = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    angles = np.concatenate(
        [
            position.reshape(-1, 1) * theta ** (-np.arange(0, width, 2) / width)
            for position, width in zip((rid, cid), axes, strict=True)
        ],
        axis=-1,
    )
    return tuple(fn(angles).astype(np.float32)[None, None, :, :, None] for fn in (np.cos, np.sin))


def _image_rope(graph, tensor, tables):
    shape = tuple(tensor.shape)
    pairs = (*shape[:-1], shape[-1] // 2, 2)
    x = graph.cast(graph.reshape(tensor, pairs), trt.float32)
    left = graph.slice(x, (0,) * 5, (*pairs[:-1], 1))
    right = graph.slice(x, (0, 0, 0, 0, 1), (*pairs[:-1], 1))
    swapped = graph.concat([graph.unary(right, trt.UnaryOperation.NEG), left], axis=4)
    cos, sin = tables
    rotated = graph.add(graph.mul(x, cos), graph.mul(swapped, sin))
    return graph.cast(graph.reshape(rotated, shape), tensor.dtype)


def _linear(graph, weights, x, stem, *, bias=False):
    offset = weights[f"{stem}.bias"] if bias else None
    return graph.linear(x, weights[f"{stem}.weight"], offset)


def _chunks(graph, x, count):
    batch, rows, width = x.shape
    part = width // count
    return [graph.slice(x, (0, 0, i * part), (batch, rows, part)) for i in range(count)]


def _heads(graph, x, heads):
    batch, length, width = x.shape
    return graph.transpose(graph.reshape(x, (batch, length, heads, width // heads)), (0, 2, 1, 3))


def _attention(graph, weights, image, text, prefix, heads, tables, mask):
    q, k, v = (
        _heads(graph, x, heads)
        for x in _chunks(graph, _linear(graph, weights, image, f"{prefix}.img_qkv_proj"), 3)
    )
    tk, tv = (
        _heads(graph, x, heads)
        for x in _chunks(graph, _linear(graph, weights, text, f"{prefix}.txt_kv_proj"), 2)
    )
    q, k, tk = (
        graph.rms_norm(x, weights[f"{prefix}.{name}.weight"], 1e-6)
        for x, name in ((q, "norm_q"), (k, "norm_k"), (tk, "norm_added_k"))
    )
    q = _image_rope(graph, q, tables)
    k = graph.concat([tk, _image_rope(graph, k, tables)], axis=2)
    v = graph.concat([tv, v], axis=2)
    q32 = graph.cast(q, trt.float32)
    q = graph.cast(graph.mul(q32, graph.scalar(float(q.shape[-1]) ** -0.5, q32)), q.dtype)
    output = graph.attention(q, k, v, mask)
    output = graph.reshape(graph.transpose(output, (0, 2, 1, 3)), tuple(image.shape))
    return _linear(graph, weights, output, f"{prefix}.to_out.0")


def _modulate(graph, x, shift, scale):
    return graph.add(
        graph.mul(graph.layer_norm(x, 1e-6), graph.add(graph.scalar(1.0, scale), scale)), shift
    )


def build_transformer(graph, weights, config, profile):
    network = graph.network
    tokens = profile.rows * profile.columns
    length = profile.text_length
    channels = LATENT_CHANNELS * PATCH_SIZE**2
    latent = network.add_input("hidden_states", trt.float32, (1, tokens, channels))
    text = network.add_input("encoder_hidden_states", trt.float32, (1, length, TEXT_WIDTH))
    features = network.add_input("timestep_features", trt.float32, (1, 256))
    text_mask = network.add_input("text_mask", trt.float32, (1, length))

    # Keep the full image visible and mask text padding only.
    padding = graph.mul(
        graph.sub(graph.scalar(1.0, text_mask), text_mask), graph.scalar(-1e9, text_mask)
    )
    mask = graph.reshape(
        graph.concat([padding, graph.constant(np.zeros((1, tokens)), trt.float32)], axis=1),
        (1, 1, 1, length + tokens),
    )
    tables = tuple(
        graph.constant(x, trt.float32)
        for x in image_rotary_tables(
            profile.rows, profile.columns, config["axes_dim"], config["theta"]
        )
    )
    image = _linear(graph, weights, graph.cast(latent, graph.dtype), "img_in", bias=True)
    text = _linear(graph, weights, graph.cast(text, graph.dtype), "txt_in", bias=True)
    vec = _linear(graph, weights, graph.cast(features, graph.dtype), "time_in.in_layer", bias=True)
    vec = _linear(graph, weights, graph.silu(vec), "time_in.out_layer", bias=True)
    vec = graph.silu(graph.reshape(vec, (1, 1, config["hidden_size"])))

    for i in range(config["depth"]):
        block = f"blocks.{i}"
        mod = _linear(graph, weights, vec, f"{block}.modulation.lin", bias=True)
        sa, ca, ga, sf, cf, gf = _chunks(graph, mod, 6)
        h = _modulate(graph, image, sa, ca)
        h = _attention(
            graph, weights, h, text, f"{block}.attention", config["num_heads"], tables, mask
        )
        image = graph.add(image, graph.mul(ga, h))
        h = _modulate(graph, image, sf, cf)
        gate = graph.gelu_tanh(_linear(graph, weights, h, f"{block}.gate_proj"))
        up = _linear(graph, weights, h, f"{block}.up_proj")
        mlp = _linear(graph, weights, graph.mul(gate, up), f"{block}.down_proj")
        image = graph.add(image, graph.mul(gf, mlp))

    mod = _linear(graph, weights, vec, "final_layer.adaLN_modulation.1", bias=True)
    shift, scale = _chunks(graph, mod, 2)
    output = _linear(
        graph, weights, _modulate(graph, image, shift, scale), "final_layer.linear", bias=True
    )
    output = graph.cast(output, trt.float32)
    output.name = "noise_pred"
    network.mark_output(output)
