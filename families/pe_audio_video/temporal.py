# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video temporal encoding, nearest alignment and audio-video fusion."""

import numpy as np
import tensorrt as trt


def interleaved_rotary(g, x, heads, dim, angles):
    batch, length = x.shape[:2]
    pair = g.reshape(x, (batch, length, heads, dim // 2, 2))
    a = g.slice(pair, (0, 0, 0, 0, 0), (batch, length, heads, dim // 2, 1))
    b = g.slice(pair, (0, 0, 0, 0, 1), (batch, length, heads, dim // 2, 1))
    cos, sin = g.constant(np.cos(angles)), g.constant(np.sin(angles))
    first = g.sub(g.mul(a, cos), g.mul(b, sin))
    second = g.add(g.mul(a, sin), g.mul(b, cos))
    return g.reshape(g.cat([first, second], 4), (batch, length, heads * dim))


def conv1d(g, x, padding, name):
    weight = g.weight(name + ".weight")
    layer = g.n.add_convolution_nd(
        x,
        weight.shape[0],
        (weight.shape[-1], 1),
        g.kernel(weight[..., None], x),
        g.kernel(g.weight(name + ".bias"), x),
    )
    layer.padding_nd = (padding, 0)
    return layer.get_output(0)


def groupnorm(g, x, name):
    """Group norm with FP32 statistics; the result has the type of ``x``."""
    dtype = x.dtype
    x = g.cast(x, trt.float32)
    axes = 2 | 4 | 8
    mean = g.n.add_reduce(x, trt.ReduceOperation.AVG, axes, True).get_output(0)
    centered = g.sub(x, mean)
    var = g.n.add_reduce(g.mul(centered, centered), trt.ReduceOperation.AVG, axes, True).get_output(
        0
    )
    norm = g.cast(g.div(centered, g.unary(g.add(var, 1e-5), trt.UnaryOperation.SQRT)), dtype)
    return g.add(
        g.mul(norm, g.constant(g.weight(name + ".weight").reshape(1, -1, 1, 1), like=dtype)),
        g.constant(g.weight(name + ".bias").reshape(1, -1, 1, 1), like=dtype),
    )


def encoder(g, x, c, p, debug=False):
    length = x.shape[1] + 1
    h = c["hidden_size"]
    x = g.cat([g.constant(g.weight(p + ".patch_embedder.class_embedding")), x], 1)
    x = g.transpose(g.reshape(x, (1, length, h, 1)), (0, 2, 1, 3))
    skip = x
    for i in (1, 2):
        name = p + f".patch_embedder.resnet_block.block{i}"
        x = conv1d(g, g.silu(groupnorm(g, x, name + ".groupnorm")), 1, name + ".project")
    x = g.transpose(g.reshape(g.add(x, skip), (1, h, length)), (0, 2, 1))
    if debug:
        g.output(x, p + "_patches")
    heads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    inverse = np.float32(1) / np.float32(c["rope_parameters"]["rope_theta"]) ** (
        np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    )
    angles = (np.arange(length, dtype=np.float32)[:, None] * inverse[None])[None, :, None, :, None]
    for i in range(c["num_hidden_layers"]):
        b = p + f".layers.{i}"
        y = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = g.linear(y, b + ".self_attn.q_proj", False)
        k = g.linear(y, b + ".self_attn.k_proj", False)
        q = g.reshape(
            g.rms(
                g.reshape(q, (1, length, heads, dim)), b + ".self_attn.q_norm", c["rms_norm_eps"]
            ),
            (1, length, heads * dim),
        )
        k = g.reshape(
            g.rms(g.reshape(k, (1, length, kv, dim)), b + ".self_attn.k_norm", c["rms_norm_eps"]),
            (1, length, kv * dim),
        )
        q = interleaved_rotary(g, q, heads, dim, angles)
        k = interleaved_rotary(g, k, kv, dim, angles)
        v = g.linear(y, b + ".self_attn.v_proj", False)
        x = g.add(x, g.linear(g.attention(q, k, v, heads, kv, dim), b + ".self_attn.o_proj", False))
        x = g.add(
            x, g.mlp(g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"]), b + ".mlp")
        )
        if debug:
            g.output(x, p + f"_layer_{i}")
    x = g.linear(g.rms(x, p + ".norm", c["rms_norm_eps"]), p + ".output", False)
    return x


def video(g, c, frames=2, debug=False):
    logits = g.n.add_input(
        "vision_logits", trt.float32, (1, frames, c["vision_config"]["num_classes"])
    )
    squared = g.n.add_reduce(g.mul(logits, logits), trt.ReduceOperation.SUM, 4, True).get_output(0)
    norm = g.binary(g.unary(squared, trt.UnaryOperation.SQRT), 1e-12, trt.ElementWiseOperation.MAX)
    logits = g.cast(g.div(logits, norm), g.dtype)
    p = "video_model.video_encoder"
    x = g.linear(logits, p + ".embedder.proj", False)
    x = g.linear(x, p + ".embedder.data_proj")
    x = encoder(g, x, c, p, debug)
    g.output(g.slice(x, (0, 1, 0), (1, frames, c["hidden_size"])), "video_hidden")


def fusion(g, c, audio_frames=50, video_frames=2, debug=False):
    h = c["hidden_size"]
    audio = g.input("audio_hidden", (1, audio_frames, c["audio_config"]["hidden_size"]))
    video = g.input("video_hidden", (1, video_frames, c["video_config"]["hidden_size"]))
    p = "audio_video_encoder"
    projection = g.weight(p + ".embedder.video_proj.weight")[:, :, 0]
    value = g.n.add_matrix_multiply(
        video, trt.MatrixOperation.NONE, g.constant(projection[None]), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    value = g.add(value, g.constant(g.weight(p + ".embedder.video_proj.bias")[None, None]))
    indices = g.constant(
        np.floor(np.arange(audio_frames) * video_frames / audio_frames).astype(np.int32), np.int32
    )
    value = g.n.add_gather(value, indices, 1).get_output(0)
    value = g.norm(value, p + ".embedder.video_norm", 1e-5)
    x = g.linear(g.cat([audio, value], 2), p + ".embedder.concat_modality_proj")
    x = g.linear(x, p + ".embedder.data_proj")
    x = encoder(g, x, c, p, debug)
    pooled = g.reshape(g.slice(x, (0, 0, 0), (1, 1, h)), (1, h))
    g.output(
        g.linear(
            g.norm(pooled, "audio_video_head.layer_norm", 1e-6), "audio_video_head.proj", False
        ),
        "embedding",
    )
