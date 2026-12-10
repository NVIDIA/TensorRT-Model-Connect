# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mimi's causal waveform encoder and split residual quantizer."""

import numpy as np

from .config import CODEBOOK_SIZE, CODEBOOKS, FRAME_SAMPLES, MIMI_WINDOW

WIDTH = 512
HEADS = 8
HEAD_DIM = 64
FFN = 2048
QUANT_WIDTH = 256
STRIDES = (4, 5, 6, 8)


def conv_specs():
    yield "encoder.layers.0.conv", 64, 1, 7, 1
    for stage, stride in enumerate(STRIDES):
        idx = 3 * stage + 1
        channels = 64 * 2**stage
        yield f"encoder.layers.{idx}.block.1.conv", channels // 2, channels, 3, 1
        yield f"encoder.layers.{idx}.block.3.conv", channels, channels // 2, 1, 1
        yield f"encoder.layers.{idx + 2}.conv", 2 * channels, channels, 2 * stride, stride
    yield "encoder.layers.14.conv", WIDTH, 1024, 3, 1
    yield "downsample.conv", WIDTH, WIDTH, 4, 2


def quantizers():
    for kind, count in (("semantic", 1), ("acoustic", CODEBOOKS - 1)):
        yield f"codec_model.quantizer.{kind}_residual_vector_quantizer", count


def mimi_weights():
    result = {}
    for key, out_channels, in_channels, kernel, _ in conv_specs():
        prefix = f"codec_model.{key}"
        result[prefix + ".weight"] = (out_channels, in_channels, kernel)
        if not key.startswith("downsample"):
            result[prefix + ".bias"] = (out_channels,)
    for idx in range(8):
        prefix = f"codec_model.encoder_transformer.layers.{idx}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            result[prefix + name + ".weight"] = (WIDTH,)
            result[prefix + name + ".bias"] = (WIDTH,)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            result[prefix + f"self_attn.{name}.weight"] = (WIDTH, WIDTH)
        result[prefix + "mlp.fc1.weight"] = (FFN, WIDTH)
        result[prefix + "mlp.fc2.weight"] = (WIDTH, FFN)
        result[prefix + "mlp_layer_scale.scale"] = (WIDTH,)
        result[prefix + "self_attn_layer_scale.scale"] = (WIDTH,)
    for prefix, count in quantizers():
        result[prefix + ".input_proj.weight"] = (QUANT_WIDTH, WIDTH, 1)
        for idx in range(count):
            base = prefix + f".layers.{idx}.codebook."
            result[base + "cluster_usage"] = (CODEBOOK_SIZE,)
            result[base + "embed_sum"] = (CODEBOOK_SIZE, QUANT_WIDTH)
    return result


def convolution(graph, x, spec):
    import tensorrt as trt

    key, outputs, inputs, kernel, stride = spec
    prefix = f"codec_model.{key}"
    weight = graph.weights[prefix + ".weight"].reshape(outputs, inputs, 1, kernel)
    bias = graph.weights.get(prefix + ".bias")
    layer = graph.net.add_convolution_nd(x, outputs, (1, kernel), weight,
                                         trt.Weights(trt.float32) if bias is None else bias)
    layer.stride_nd = (1, stride)
    if not key.startswith("downsample"):
        layer.pre_padding = (0, kernel - stride)
    return layer.get_output(0)


def sliding_mask(frames, width):
    positions = np.arange(frames, dtype=np.int32)
    # The cache retains width - 1 keys before each two-position codec chunk.
    chunk_start = positions - positions % 2
    keep = (positions[None, :] <= positions[:, None]) & (
        positions[None, :] >= (chunk_start - width + 1)[:, None]
    )
    return np.where(keep, np.float32(0), np.float32(-np.inf))[None, :, :]


def encoder_transformer(graph, x, frames):
    from .graph import rotary_tables

    mask = graph.constant(sliding_mask(frames, MIMI_WINDOW))
    cos, sin = [graph.constant(values[None, :, :])
                for values in rotary_tables(frames, HEAD_DIM, 10_000.0)]

    def split_heads(tensor):
        return graph.reshape(graph.reshape(tensor, (frames, HEADS, HEAD_DIM)),
                             (HEADS, frames, HEAD_DIM), (1, 0, 2))

    for idx in range(8):
        prefix = f"codec_model.encoder_transformer.layers.{idx}."
        normalized = graph.layer_norm(x, prefix + "input_layernorm", 1e-5)
        q, k, v = [split_heads(graph.linear(normalized, prefix + f"self_attn.{part}_proj"))
                   for part in ("q", "k", "v")]
        attention = graph.attention(graph.rotary(q, cos, sin), graph.rotary(k, cos, sin), v, mask)
        attention = graph.linear(graph.reshape(attention, (frames, WIDTH), (1, 0, 2)),
                                 prefix + "self_attn.o_proj")
        scale = graph.parameter(prefix + "self_attn_layer_scale.scale", (1, WIDTH))
        x = graph.op(x, graph.op(attention, scale, "PROD"), "SUM")
        normalized = graph.layer_norm(x, prefix + "post_attention_layernorm", 1e-5)
        activated = graph.activate(graph.linear(normalized, prefix + "mlp.fc1"), "GELU_ERF")
        mlp = graph.linear(activated, prefix + "mlp.fc2")
        scale = graph.parameter(prefix + "mlp_layer_scale.scale", (1, WIDTH))
        x = graph.op(x, graph.op(mlp, scale, "PROD"), "SUM")
    return x


def codebook(graph, x, prefix):
    import tensorrt as trt

    # Inference derives centroids from the stored sums and usage.
    count = graph.weights[prefix + "cluster_usage"]
    if np.any(count < 0):
        raise ValueError(f"Negative Mimi cluster usage {prefix}")
    centers = graph.weights[prefix + "embed_sum"] / np.maximum(count[:, None], np.float32(1e-5))
    # The term ||x||² is independent of the centroid.
    center_norm = np.square(centers).sum(axis=1, dtype=np.float32)
    if not np.isfinite(center_norm).all():
        raise ValueError(f"Nonfinite Mimi codebook norms {prefix}")
    table = graph.constant(centers)
    product = graph.matmul(x, graph.constant(centers * np.float32(2)), transpose=True)
    scores = graph.op(graph.constant(center_norm[None, :]), product, "SUB")
    ids = graph.net.add_topk(scores, trt.TopKOperation.MIN, 1, 1 << 1, trt.int32).get_output(1)
    selected = graph.gather(table, graph.reshape(ids, (x.shape[0],)))
    return ids, graph.op(x, selected, "SUB")


def build_mimi(weights, frames, verbose):
    import tensorrt as trt

    from .graph import compile_plan

    def configure(graph):
        waveform = graph.net.add_input("audio", trt.float32, (1, 1, 1, frames * FRAME_SAMPLES))
        specs = iter(conv_specs())
        x = convolution(graph, waveform, next(specs))
        for _ in STRIDES:
            residual = convolution(graph, graph.activate(x, "ELU"), next(specs))
            residual = convolution(graph, graph.activate(residual, "ELU"), next(specs))
            x = convolution(graph, graph.activate(graph.op(x, residual, "SUM"), "ELU"), next(specs))
        x = convolution(graph, graph.activate(x, "ELU"), next(specs))
        encoder_frames = 2 * frames
        x = encoder_transformer(graph, graph.reshape(x, (encoder_frames, WIDTH), (0, 2, 3, 1)),
                                encoder_frames)
        x = graph.reshape(graph.reshape(x, (encoder_frames, WIDTH), (1, 0)),
                          (1, WIDTH, 1, encoder_frames))
        first = graph.slice(x, (0, 0, 0, 0), (1, WIDTH, 1, 1))
        x = convolution(graph, graph.concat([first, first, x], axis=3), next(specs))
        x = graph.reshape(x, (frames, WIDTH), (0, 2, 3, 1))

        codes = []
        for prefix, count in quantizers():
            weight = graph.parameter(prefix + ".input_proj.weight", (QUANT_WIDTH, WIDTH))
            residual = graph.matmul(x, weight, transpose=True)
            for idx in range(count):
                ids, residual = codebook(graph, residual, prefix + f".layers.{idx}.codebook.")
                codes.append(ids)
        graph.output("audio_codes", graph.concat(codes, axis=1))

    return compile_plan(weights, verbose, configure)
