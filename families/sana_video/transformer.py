# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT lowering of the SANA-Video 480p denoiser."""

import math

import numpy as np
import tensorrt as trt


def _linear(g, weights, x, key, quant=None):
    if quant is None or not quant.quantized(key):
        return g.linear(x, weights[key + ".weight"], weights.get(key + ".bias"))
    y = quant.linear(g, x, weights[key + ".weight"], key)
    bias = weights.get(key + ".bias")
    if bias is None:
        return y
    return g.add(y, g.constant(bias.reshape((1,) * (len(y.shape) - 1) + bias.shape), y.dtype))


def _matmul(g, left, right, *, transpose_right=False):
    op = trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE
    return g.network.add_matrix_multiply(left, trt.MatrixOperation.NONE, right, op).get_output(0)


def _conv(g, weights, x, key, *, stride=None, padding=None, groups=1, quant=None):
    weight = weights[key + ".weight"]
    channels = weight.shape[0]
    if quant is not None and quant.quantized(key):
        result = quant.conv(g, x, weight, key)
    else:
        layer = g.network.add_convolution_nd(
            x, channels, weight.shape[2:], trt.Weights(), trt.Weights()
        )
        layer.set_input(1, g.constant(weight, x.dtype))
        if stride is not None:
            layer.stride_nd = stride
        if padding is not None:
            layer.padding_nd = padding
        layer.num_groups = groups
        result = layer.get_output(0)
    bias = weights.get(key + ".bias")
    if bias is not None:
        result = g.add(
            result, g.constant(bias.reshape(1, channels, *([1] * (weight.ndim - 2))), x.dtype)
        )
    return result


def _rope(g, frames, height, width, head_dim):
    spatial_dim = 2 * (head_dim // 6)
    dims = (head_dim - 2 * spatial_dim, spatial_dim, spatial_dim)
    positions = np.indices((frames, height, width))
    angles = [
        position[..., None] * (10000.0 ** (-np.arange(0, dim, 2, dtype=np.float64) / dim))
        for position, dim in zip(positions, dims, strict=True)
    ]
    frequencies = np.concatenate(angles, axis=-1).reshape(1, 1, -1, head_dim // 2)
    return g.constant(np.cos(frequencies), trt.float32), g.constant(
        np.sin(frequencies), trt.float32
    )


def _rotate(g, x, rope):
    shape = tuple(x.shape)
    pairs = g.reshape(x, (*shape[:-1], shape[-1] // 2, 2))
    even = g.network.add_slice(pairs, (0, 0, 0, 0, 0), (*shape[:-1], shape[-1] // 2, 1), (1,) * 5)
    odd = g.network.add_slice(pairs, (0, 0, 0, 0, 1), (*shape[:-1], shape[-1] // 2, 1), (1,) * 5)
    cos, sin = (g.reshape(entry, (*entry.shape, 1)) for entry in rope)
    yr = g.sub(g.mul(even.get_output(0), cos), g.mul(odd.get_output(0), sin))
    yi = g.add(g.mul(odd.get_output(0), cos), g.mul(even.get_output(0), sin))
    return g.reshape(g.concat([yr, yi], 4), shape)


def _split_heads(g, tensor, heads):
    batch, tokens, channels = tensor.shape
    return g.transpose(g.reshape(tensor, (batch, tokens, heads, channels // heads)), (0, 2, 1, 3))


def _linear_attention(g, q, k, v, rope):
    # The denominator uses non-rotated nonnegative features. Keep the entire
    # reduction and contraction in FP32, including the 1e-15 stabilizer, and
    # round the result once to the compute type.
    dtype = q.dtype
    q, k, v = (g.cast(entry, trt.float32) for entry in (q, k, v))
    q = g.activation(q, trt.ActivationType.RELU)
    k = g.activation(k, trt.ActivationType.RELU)
    k_sum = g.network.add_reduce(k, trt.ReduceOperation.SUM, 1 << 2, True).get_output(0)
    normalizer = _matmul(g, q, k_sum, transpose_right=True)
    normalizer = g.add(normalizer, g.scalar(1e-15, normalizer))
    rq = _rotate(g, q, rope)
    rk = _rotate(g, k, rope)
    rk_transposed = g.transpose(rk, (0, 1, 3, 2))
    kv = _matmul(g, rk_transposed, v)
    return g.cast(g.div(_matmul(g, rq, kv), normalizer), dtype)


def _attention(g, weights, inputs, key, heads, *, rope=None, mask=None, quant=None):
    hidden, context = inputs
    q = _linear(g, weights, hidden, key + ".to_q", quant)
    k = _linear(g, weights, context, key + ".to_k", quant)
    v = _linear(g, weights, context, key + ".to_v", quant)
    q = _split_heads(g, g.rms_norm(q, weights[key + ".norm_q.weight"], 1e-5), heads)
    k = _split_heads(g, g.rms_norm(k, weights[key + ".norm_k.weight"], 1e-5), heads)
    v = _split_heads(g, v, heads)
    if rope is not None:
        attention = _linear_attention(g, q, k, v, rope)
    else:
        q = g.mul(q, g.scalar(1 / math.sqrt(q.shape[-1]), q))
        attention = g.fp32_attention(q, k, v, mask)
    batch, _, tokens, head_dim = attention.shape
    merged = g.reshape(g.transpose(attention, (0, 2, 1, 3)), (batch, tokens, heads * head_dim))
    return _linear(g, weights, merged, key + ".to_out.0", quant)


def _feedforward(g, weights, x, key, grid, quant=None):
    frames, height, width = grid
    _, _, channels = x.shape
    x = g.reshape(g.transpose(x, (0, 2, 1)), (channels, frames, height, width))
    x = g.transpose(x, (1, 0, 2, 3))
    x = g.silu(_conv(g, weights, x, key + ".conv_inverted", quant=quant))
    expanded = x.shape[1]
    x = _conv(g, weights, x, key + ".conv_depth", padding=(1, 1), groups=expanded)
    first = g.slice(x, (0, 0, 0, 0), (frames, expanded // 2, height, width))
    gate = g.slice(x, (0, expanded // 2, 0, 0), tuple(first.shape))
    x = _conv(g, weights, g.mul(first, g.silu(gate)), key + ".conv_point", quant=quant)
    x = g.reshape(g.transpose(x, (1, 0, 2, 3)), (1, channels, frames, height * width))
    x = g.add(x, _conv(g, weights, x, key + ".conv_temp", padding=(1, 0)))
    return g.transpose(g.reshape(x, (1, channels, frames * height * width)), (0, 2, 1))


def _affine(g, x, shift, scale, dtype=None):
    """LayerNorm then FP32 ``x * (1 + scale) + shift``, rounded once to ``dtype``."""
    x = g.layer_norm(x, None, None, 1e-6, output_dtype=trt.float32)
    modulated = g.add(g.mul(x, g.add(g.scalar(1.0, scale), scale)), shift)
    return g.cast(modulated, g.dtype if dtype is None else dtype)


def _modulation(g, embedding, table):
    rows, channels = table.shape
    # The output block broadcasts one encoded timestep across shift and scale.
    # A transformer block already has six projected rows.
    values = g.add(g.reshape(embedding, (1, -1, channels)), g.constant(table[None], trt.float32))
    return [g.slice(values, (0, index, 0), (1, 1, channels)) for index in range(rows)]


def _time_embedding(g, weights, timestep):
    frequencies = np.exp(-np.log(10000.0) * np.arange(128) / 128).astype(np.float32)
    angles = g.mul(timestep, g.constant(frequencies[None], trt.float32))
    encoding = g.concat(
        [g.unary(angles, trt.UnaryOperation.COS), g.unary(angles, trt.UnaryOperation.SIN)], 1
    )
    x = _linear(g, weights, encoding, "time_embed.emb.timestep_embedder.linear_1")
    return _linear(g, weights, g.silu(x), "time_embed.emb.timestep_embedder.linear_2")


def _block(g, weights, x, index, cond, grid, rotary, mask, config, quant=None):
    key = f"transformer_blocks.{index}"
    embedded_time, context = cond
    m0, m1, m2, m3, m4, m5 = _modulation(g, embedded_time, weights[key + ".scale_shift_table"])
    y = _affine(g, x, m0, m1)
    y = _attention(
        g, weights, (y, y), key + ".attn1", config["num_attention_heads"], rope=rotary, quant=quant
    )
    x = g.add(x, g.mul(g.cast(m2, x.dtype), y))
    y = _attention(
        g,
        weights,
        (x, context),
        key + ".attn2",
        config["num_cross_attention_heads"],
        mask=mask,
        quant=quant,
    )
    x = g.add(x, y)
    y = _affine(g, x, m3, m4)
    y = _feedforward(g, weights, y, key + ".ff", grid, quant)
    return g.add(x, g.mul(g.cast(m5, x.dtype), y))


def define_transformer(g, weights, config, latent_shape, text_length, quant=None):
    """Define the denoiser; ``quant`` (a ``quantization.QuantContext``) makes projections FP8."""
    _, channels, frames, height, width = latent_shape
    patch = tuple(config["patch_size"])
    grid = tuple(
        extent // step for extent, step in zip((frames, height, width), patch, strict=True)
    )
    net = g.network
    x = net.add_input("latents", trt.float32, latent_shape)
    context = net.add_input(
        "prompt_embeddings", trt.float32, (1, text_length, config["caption_channels"])
    )
    mask = net.add_input("prompt_bias", trt.float32, (1, 1, 1, text_length))
    timestep = net.add_input("timestep", trt.float32, (1, 1))

    x = _conv(g, weights, g.cast(x, g.dtype), "patch_embedding", stride=patch)
    x = g.transpose(g.reshape(x, (1, x.shape[1], math.prod(grid))), (0, 2, 1))
    embedded_time = _time_embedding(g, weights, timestep)
    modulation = _linear(g, weights, g.silu(embedded_time), "time_embed.linear")
    context = _linear(g, weights, g.cast(context, g.dtype), "caption_projection.linear_1")
    context = _linear(g, weights, g.gelu_tanh(context), "caption_projection.linear_2")
    context = g.rms_norm(context, weights["caption_norm.weight"], 1e-5)
    rotary = _rope(g, *grid, config["attention_head_dim"])
    for index in range(config["num_layers"]):
        x = _block(g, weights, x, index, (modulation, context), grid, rotary, mask, config, quant)

    shift, scale = _modulation(g, embedded_time, weights["scale_shift_table"])
    x = _linear(g, weights, _affine(g, x, shift, scale, trt.float32), "proj_out")
    x = g.reshape(x, (1, *grid, *patch, channels))
    x = g.reshape(g.transpose(x, (0, 7, 1, 4, 2, 5, 3, 6)), latent_shape)
    x.name = "velocity"
    net.mark_output(x)
