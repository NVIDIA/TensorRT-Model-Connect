# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base HunyuanImage 2.1 transformer topology."""

import math
from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import trt_ops as ops
from .position import image_rotary_angles
from .weights import read_json, read_safetensors, take, write_plan

_EPS = 1e-6


class Denoiser:
    def __init__(self, graph, weights, config, height, width, quant=None):
        self.g = graph
        self.weights = weights
        # Optional QuantContext: the projections it names become FP8 products.
        self.quant = quant
        self.heads = config["num_attention_heads"]
        self.depth = config["attention_head_dim"]
        self.hidden = self.heads * self.depth
        self.inner = int(self.hidden * config["mlp_ratio"])
        self.image_tokens = height * width
        angles = image_rotary_angles(height, width, config["rope_axes_dim"], config["rope_theta"])
        self.cos = ops.constant(graph, np.cos(angles)[:, None, :])
        self.sin = ops.constant(graph, np.sin(angles)[:, None, :])

    def linear(self, x, name, width):
        w = take(self.weights, name + ".weight", (width, int(x.shape[-1])))
        b = take(self.weights, name + ".bias", (width,))
        if self.quant is None or name not in self.quant.input_scales:
            return ops.linear(self.g, x, w, b)
        g = self.g
        lead = (1,) * (len(x.shape) - 2)
        result = self.quant.matmul(g.network, ops.cast(g, x, g.compute), name, w)
        return ops.add(g, result, ops.constant_compute(g, np.asarray(b).reshape(*lead, 1, -1)))

    def chunks(self, x, count):
        return [ops.slice_axis(self.g, x, 1, i * self.hidden, self.hidden) for i in range(count)]

    def affine_norm(self, x, name):
        g = self.g
        length = int(x.shape[-1])
        x = ops.cast(g, x, ops.FP32)
        weight = take(self.weights, name + ".weight", (length,))
        bias = take(self.weights, name + ".bias", (length,))
        scale = ops.constant(g, weight.astype(np.float32)[None, :])
        offset = ops.constant(g, bias.astype(np.float32)[None, :])
        layer = g.network.add_normalization(x, scale, offset, 1 << 1)
        layer.epsilon = _EPS
        return ops.cast(g, layer.get_output(0), g.compute)

    def rotate(self, x):
        g = self.g
        tokens = int(x.shape[0])
        image = ops.slice_axis(g, x, 0, 0, self.image_tokens)
        fp32 = ops.cast(g, image, ops.FP32)
        low = ops.slice_axis(g, fp32, 2, 0, self.depth // 2, 2)
        high = ops.slice_axis(g, fp32, 2, 1, self.depth // 2, 2)
        real = ops.sub(g, ops.mul(g, low, self.cos), ops.mul(g, high, self.sin))
        imag = ops.add(g, ops.mul(g, high, self.cos), ops.mul(g, low, self.sin))
        half_shape = (self.image_tokens, self.heads, self.depth // 2, 1)
        rotated = ops.concat(
            g, [ops.reshape(g, real, half_shape), ops.reshape(g, imag, half_shape)], 3
        )
        rotated = ops.cast(g, ops.reshape(g, rotated, ops.shape_of(image)), g.compute)
        if tokens == self.image_tokens:
            return rotated
        tail = ops.slice_axis(g, x, 0, self.image_tokens, tokens - self.image_tokens)
        return ops.concat(g, [rotated, tail], 0)

    def qkv(self, x, prefix, *, refiner=False, text_stream=False, rotate=False):
        g = self.g
        projection = (
            ("add_q_proj", "add_k_proj", "add_v_proj") if text_stream else ("to_q", "to_k", "to_v")
        )
        shape = (int(x.shape[0]), self.heads, self.depth)
        q, k, v = [
            ops.reshape(g, self.linear(x, prefix + "." + name, self.hidden), shape)
            for name in projection
        ]
        if not refiner:
            norm = ".norm_added_" if text_stream else ".norm_"
            q = ops.rms_norm(
                g, q, take(self.weights, prefix + norm + "q.weight", (self.depth,)), _EPS
            )
            k = ops.rms_norm(
                g, k, take(self.weights, prefix + norm + "k.weight", (self.depth,)), _EPS
            )
        if rotate:
            q, k = self.rotate(q), self.rotate(k)
        return q, k, v

    def attend(self, qkv, mask):
        g = self.g
        n = int(qkv[0].shape[0])
        heads = [
            ops.reshape(g, ops.transpose(g, x, (1, 0, 2)), (1, self.heads, n, self.depth))
            for x in qkv
        ]
        result = ops.attention(g, *heads, mask=mask)
        return ops.reshape(g, ops.transpose(g, result, (0, 2, 1, 3)), (n, self.hidden))

    def mlp(self, x, prefix, inner, act=ops.gelu_tanh):
        return self.linear(
            act(self.g, self.linear(x, prefix + ".net.0.proj", inner)),
            prefix + ".net.2",
            self.hidden,
        )

    def modulate(self, x, shift, scale):
        g = self.g
        return ops.add(
            g, ops.mul(g, ops.layer_norm(g, x, _EPS), ops.add_scalar(g, scale, 1.0)), shift
        )

    def refiner(self, x, mask, time, layers):
        g = self.g
        prefix = "context_embedder"
        n = int(x.shape[0])
        mask_column = ops.reshape(g, mask, (n, 1))
        x_fp32 = ops.cast(g, x, ops.FP32)
        numerator = _reduce(g, ops.mul(g, x_fp32, mask_column), 0)
        denominator = _reduce(g, mask_column, 0)
        reciprocal = g.network.add_unary(denominator, ops.trt.UnaryOperation.RECIP).get_output(0)
        pooled = ops.cast(g, ops.mul(g, numerator, reciprocal), g.compute)
        time_text = prefix + ".time_text_embed."
        embedding = ops.add(
            g,
            self.embed(time, time_text + "timestep_embedder"),
            self.embed(pooled, time_text + "text_embedder"),
        )

        valid = ops.mul(g, mask_column, ops.reshape(g, mask, (1, n)))
        # The first key stays valid even for padded query positions.
        later = ops.slice_axis(g, valid, 1, 1, n - 1)
        valid = ops.concat(g, [ops.constant(g, np.ones((n, 1), np.float32)), later], 1)
        scores = _attention_bias(g, valid, (1, 1, n, n))

        x = self.linear(x, prefix + ".proj_in", self.hidden)
        for i in range(layers):
            name = f"{prefix}.token_refiner.refiner_blocks.{i}"
            gate_a, gate_m = self.chunks(
                self.linear(ops.silu(g, embedding), name + ".norm_out.linear", 2 * self.hidden), 2
            )
            normed = self.affine_norm(x, name + ".norm1")
            output = self.attend(self.qkv(normed, name + ".attn", refiner=True), scores)
            x = ops.add(
                g, x, ops.mul(g, gate_a, self.linear(output, name + ".attn.to_out.0", self.hidden))
            )
            mlp = self.mlp(
                self.affine_norm(x, name + ".norm2"), name + ".ff", 4 * self.hidden, ops.silu
            )
            x = ops.add(g, x, ops.mul(g, gate_m, mlp))
        return x

    def embed(self, x, prefix):
        projected = self.linear(x, prefix + ".linear_1", self.hidden)
        return self.linear(ops.silu(self.g, projected), prefix + ".linear_2", self.hidden)

    def glyph(self, x):
        g = self.g
        prefix = "context_embedder_2"
        x = self.affine_norm(x, prefix + ".norm")
        for i in (1, 2):
            x = _gelu(g, self.linear(x, f"{prefix}.linear_{i}", 2048))
        return self.linear(x, prefix + ".linear_3", self.hidden)

    def dual(self, image, text, time, mask, index):
        g = self.g
        prefix = f"transformer_blocks.{index}"
        cond = ops.silu(g, time)
        encodings = [
            self.chunks(self.linear(cond, f"{prefix}.{block}.linear", 6 * self.hidden), 6)
            for block in ("norm1", "norm1_context")
        ]
        modulated = [
            self.modulate(x, chunks[0], chunks[1])
            for x, chunks in zip((image, text), encodings, strict=True)
        ]
        attn = prefix + ".attn"
        img_qkv = self.qkv(modulated[0], attn, rotate=True)
        txt_qkv = self.qkv(modulated[1], attn, text_stream=True)
        joint = [ops.concat(g, [a, b], 0) for a, b in zip(img_qkv, txt_qkv, strict=True)]
        output = self.attend(joint, mask)
        image_attn = ops.slice_axis(g, output, 0, 0, self.image_tokens)
        text_attn = ops.slice_axis(g, output, 0, self.image_tokens, int(text.shape[0]))
        return (
            self.dual_update(image, image_attn, encodings[0], attn + ".to_out.0", prefix + ".ff"),
            self.dual_update(
                text, text_attn, encodings[1], attn + ".to_add_out", prefix + ".ff_context"
            ),
        )

    def dual_update(self, x, attention, encoding, output, ff):
        g = self.g
        _, _, gate_a, shift_m, scale_m, gate_m = encoding
        x = ops.add(g, x, ops.mul(g, gate_a, self.linear(attention, output, self.hidden)))
        hidden = self.modulate(x, shift_m, scale_m)
        return ops.add(g, x, ops.mul(g, gate_m, self.mlp(hidden, ff, self.inner)))

    def single(self, x, time, mask, index):
        g = self.g
        prefix = f"single_transformer_blocks.{index}"
        shift, scale, gate = self.chunks(
            self.linear(ops.silu(g, time), prefix + ".norm.linear", 3 * self.hidden), 3
        )
        norm = self.modulate(x, shift, scale)
        mlp = ops.gelu_tanh(g, self.linear(norm, prefix + ".proj_mlp", self.inner))
        attn = self.attend(self.qkv(norm, prefix + ".attn", rotate=True), mask)
        output = self.linear(ops.concat(g, [attn, mlp], 1), prefix + ".proj_out", self.hidden)
        return ops.add(g, x, ops.mul(g, gate, output))


def _gelu(g, x):
    x = ops.cast(g, x, ops.FP32)
    scaled = ops.mul_scalar(g, x, 2**-0.5)
    erf = g.network.add_unary(scaled, ops.trt.UnaryOperation.ERF).get_output(0)
    return ops.cast(
        g, ops.mul(g, ops.mul_scalar(g, x, 0.5), ops.add_scalar(g, erf, 1.0)), g.compute
    )


def _reduce(g, x, axis):
    return g.network.add_reduce(
        x, ops.trt.ReduceOperation.SUM, 1 << axis, keep_dims=True
    ).get_output(0)


def _attention_bias(g, keys, shape):
    bias = ops.mul_scalar(g, ops.add_scalar(g, keys, -1.0), -ops.MASKED_SCORE)
    return ops.reshape(g, bias, shape)


def _time_features(graph, step):
    freqs = (10000 ** (-np.arange(128, dtype=np.float32) / 128))[None, :]
    scaled = ops.mul(graph, step, ops.constant(graph, freqs))
    features = [
        graph.network.add_unary(scaled, f).get_output(0)
        for f in (ops.trt.UnaryOperation.COS, ops.trt.UnaryOperation.SIN)
    ]
    return ops.cast(graph, ops.concat(graph, features, 1), graph.compute)


def _validate_dimensions(c):
    keys = (
        "in_channels",
        "out_channels",
        "num_attention_heads",
        "attention_head_dim",
        "num_layers",
        "num_single_layers",
        "num_refiner_layers",
        "text_embed_dim",
        "text_embed_2_dim",
    )
    if any(type(c[key]) is not int or c[key] <= 0 for key in keys):
        raise ValueError("HunyuanImage transformer dimensions must be positive integers")
    axes = c["rope_axes_dim"]
    if (
        not isinstance(axes, (tuple, list))
        or len(axes) != 2
        or any(type(d) is not int or d <= 0 or d % 2 for d in axes)
        or sum(axes) != c["attention_head_dim"]
    ):
        raise ValueError(
            "HunyuanImage rotary dimensions must be two even widths summing to the head dimension"
        )
    theta, ratio = c["rope_theta"], c["mlp_ratio"]
    if not all(type(v) in (int, float) and 0 < v < math.inf for v in (theta, ratio)):
        raise ValueError("HunyuanImage rotary base and MLP ratio must be positive and finite")
    inner = c["num_attention_heads"] * c["attention_head_dim"] * ratio
    if not 0 < inner <= 2**31 - 1 or int(inner) != inner:
        raise ValueError("HunyuanImage MLP width must be a positive integer")


def build_denoiser(
    directory: Path,
    output: BinaryIO,
    *,
    height: int,
    width: int,
    text_tokens: int,
    glyph_tokens: int,
    verbose: bool,
    compute=ops.BF16,
    quantization: str = "none",
) -> None:
    c = read_json(directory / "config.json")
    if (
        c["_class_name"] != "HunyuanImageTransformer2DModel"
        or c["patch_size"] != [1, 1]
        or c["qk_norm"] != "rms_norm"
        or c.get("guidance_embeds")
        or c.get("use_meanflow")
        or c["in_channels"] != c["out_channels"]
    ):
        raise ValueError("unsupported HunyuanImage transformer configuration")

    _validate_dimensions(c)
    weights = read_safetensors(directory)
    quant = None
    if quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(weights, c)
    g = ops.create_graph(
        verbose=verbose, workspace_bytes=12 << 30, optimization_level=3, compute=compute
    )
    if quant is not None:
        # Kernel names in the plan show that the FP8 products really run in FP8.
        g.config.profiling_verbosity = ops.trt.ProfilingVerbosity.DETAILED
    model = Denoiser(g, weights, c, height, width, quant)
    n = height * width
    channels = c["in_channels"]
    latents = g.network.add_input("latents", ops.FP32, (1, channels, height, width))
    step = g.network.add_input("timestep", ops.FP32, (1, 1))
    text = g.network.add_input("text", ops.FP32, (text_tokens, c["text_embed_dim"]))
    glyph = g.network.add_input("glyph", ops.FP32, (glyph_tokens, c["text_embed_2_dim"]))
    text_mask = g.network.add_input("text_mask", ops.FP32, (text_tokens,))
    glyph_mask = g.network.add_input("glyph_mask", ops.FP32, (glyph_tokens,))

    time_encoding = _time_features(g, ops.cast(g, ops.cast(g, step, g.compute), ops.FP32))
    time = model.embed(time_encoding, "time_guidance_embed.timestep_embedder")
    text = model.refiner(
        ops.cast(g, text, g.compute), text_mask, time_encoding, c["num_refiner_layers"]
    )
    glyph = model.glyph(ops.cast(g, glyph, g.compute))

    # No position encoding is applied to the joint text stream. Keeping tokens and masks
    # in their original order is equivalent to the reference's shared valid-first permutation.
    context = ops.concat(g, [glyph, text], 0)
    keys = ops.concat(g, [ops.constant(g, np.ones(n, np.float32)), glyph_mask, text_mask], 0)
    mask = _attention_bias(g, keys, (1, 1, 1, n + glyph_tokens + text_tokens))

    pixels = ops.reshape(g, ops.transpose(g, latents, (0, 2, 3, 1)), (n, channels))
    patch = take(weights, "x_embedder.proj.weight", (model.hidden, channels, 1, 1))
    bias = take(weights, "x_embedder.proj.bias", (model.hidden,))
    image = ops.linear(g, pixels, patch.reshape(model.hidden, channels), bias)
    for i in range(c["num_layers"]):
        image, context = model.dual(image, context, time, mask, i)
    sequence = ops.concat(g, [image, context], 0)
    for i in range(c["num_single_layers"]):
        sequence = model.single(sequence, time, mask, i)

    image = ops.slice_axis(g, sequence, 0, 0, n)
    scale, shift = model.chunks(
        model.linear(ops.silu(g, time), "norm_out.linear", 2 * model.hidden), 2
    )
    image = model.linear(model.modulate(image, shift, scale), "proj_out", channels)
    image = ops.transpose(g, ops.reshape(g, image, (1, height, width, channels)), (0, 3, 1, 2))
    noise = ops.cast(g, image, ops.FP32)
    noise.name = "noise"
    g.network.mark_output(noise)
    write_plan(output, ops.serialize(g, "denoiser"))
