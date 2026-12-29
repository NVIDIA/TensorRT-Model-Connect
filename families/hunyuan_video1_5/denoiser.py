# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HunyuanVideo 1.5 dual-stream 3D video transformer topology."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import trt_ops as ops
from .position import video_rotary_angles
from .weights import read_json, read_safetensors, take, validate_transformer_config, write_plan

_EPS = 1e-6
_BYT5_NORM_EPS = 1e-5
_BYT5_MLP_WIDTH = 2048


class Denoiser:
    def __init__(self, graph, weights, config, frames: int, height: int, width: int, quant=None):
        self.g = graph
        self.weights = weights
        # Optional ``quantization.QuantContext``: the projections it names become FP8 GEMMs.
        self.quant = quant
        self.heads = config["num_attention_heads"]
        self.depth = config["attention_head_dim"]
        self.hidden = self.heads * self.depth
        self.inner = int(self.hidden * config["mlp_ratio"])
        self.video_tokens = frames * height * width
        angles = video_rotary_angles(
            frames, height, width, tuple(config["rope_axes_dim"]), config["rope_theta"]
        )
        self.cos = ops.constant(graph, np.cos(angles)[:, None, :])
        self.sin = ops.constant(graph, np.sin(angles)[:, None, :])

    def linear(self, x, name: str, width: int):
        w = take(self.weights, name + ".weight", (width, int(x.shape[-1])))
        b = take(self.weights, name + ".bias", (width,))
        if self.quant is not None and self.quant.quantized(name):
            return self.quant.linear(self.g, x, w, b, name)
        return ops.linear(self.g, x, w, b)

    def chunks(self, x, count: int):
        return [ops.slice_axis(self.g, x, 1, i * self.hidden, self.hidden) for i in range(count)]

    def affine_norm(self, x, name: str, eps: float = _EPS):
        g = self.g
        length = int(x.shape[-1])
        x_fp32 = ops.cast(g, x, ops.FP32)
        weight = take(self.weights, name + ".weight", (length,))
        bias = take(self.weights, name + ".bias", (length,))
        scale = ops.constant(g, weight.astype(np.float32)[None, :])
        offset = ops.constant(g, bias.astype(np.float32)[None, :])
        layer = g.network.add_normalization(x_fp32, scale, offset, 1 << 1)
        layer.epsilon = eps
        return ops.cast(g, layer.get_output(0), g.compute)

    def rotate(self, x):
        g = self.g
        fp32 = ops.cast(g, x, ops.FP32)
        low = ops.slice_axis(g, fp32, 2, 0, self.depth // 2, 2)
        high = ops.slice_axis(g, fp32, 2, 1, self.depth // 2, 2)
        real = ops.sub(g, ops.mul(g, low, self.cos), ops.mul(g, high, self.sin))
        imag = ops.add(g, ops.mul(g, high, self.cos), ops.mul(g, low, self.sin))
        half_shape = (self.video_tokens, self.heads, self.depth // 2, 1)
        rotated = ops.concat(
            g, [ops.reshape(g, real, half_shape), ops.reshape(g, imag, half_shape)], 3
        )
        return ops.cast(g, ops.reshape(g, rotated, ops.shape_of(x)), g.compute)

    def qkv(
        self,
        x,
        prefix: str,
        *,
        refiner: bool = False,
        text_stream: bool = False,
        rotate: bool = False,
    ):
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

    def mlp(self, x, prefix: str, inner: int, act=ops.gelu_tanh):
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

    def embed(self, x, prefix: str):
        projected = self.linear(x, prefix + ".linear_1", self.hidden)
        return self.linear(ops.silu(self.g, projected), prefix + ".linear_2", self.hidden)

    def refiner(self, x, mask, time, layers: int):
        g = self.g
        prefix = "context_embedder"
        n = int(x.shape[0])
        mask_column = ops.reshape(g, mask, (n, 1))
        x_fp32 = ops.cast(g, x, ops.FP32)
        numerator = _reduce_sum(g, ops.mul(g, x_fp32, mask_column), 0)
        denominator = ops.maximum(
            g, _reduce_sum(g, mask_column, 0), ops.constant(g, np.ones((1, 1), np.float32))
        )
        pooled = ops.cast(g, ops.div(g, numerator, denominator), g.compute)
        time_text = prefix + ".time_text_embed."
        embedding = ops.add(
            g,
            self.embed(time, time_text + "timestep_embedder"),
            self.embed(pooled, time_text + "text_embedder"),
        )

        valid = ops.mul(g, mask_column, ops.reshape(g, mask, (1, n)))
        scores = _attention_bias(g, valid, (1, 1, n, n))
        mask_compute = ops.cast(g, mask_column, g.compute)

        x = self.linear(x, prefix + ".proj_in", self.hidden)
        for i in range(layers):
            name = f"{prefix}.token_refiner.refiner_blocks.{i}"
            gate_a, gate_m = self.chunks(
                self.linear(ops.silu(g, embedding), name + ".norm_out.linear", 2 * self.hidden), 2
            )
            normed = self.affine_norm(x, name + ".norm1")
            output = self.attend(
                self.qkv(normed, name + ".attn", refiner=True), _layer_mask(g, scores, i)
            )
            # Zero fully masked query rows so uniform softmax over masked sentinels has zero weight.
            output = ops.mul(g, output, mask_compute)
            x = ops.add(
                g, x, ops.mul(g, gate_a, self.linear(output, name + ".attn.to_out.0", self.hidden))
            )
            ff = self.mlp(
                self.affine_norm(x, name + ".norm2"), name + ".ff", 4 * self.hidden, ops.silu
            )
            x = ops.add(g, x, ops.mul(g, gate_m, ff))
        return x

    def glyph(self, x):
        g = self.g
        prefix = "context_embedder_2"
        x = self.affine_norm(x, prefix + ".norm", eps=_BYT5_NORM_EPS)
        for i in (1, 2):
            x = ops.gelu_erf(g, self.linear(x, f"{prefix}.linear_{i}", _BYT5_MLP_WIDTH))
        return self.linear(x, prefix + ".linear_3", self.hidden)

    def dual(self, video, text, time, mask, index: int):
        g = self.g
        prefix = f"transformer_blocks.{index}"
        cond = ops.silu(g, time)
        encodings = [
            self.chunks(self.linear(cond, f"{prefix}.{block}.linear", 6 * self.hidden), 6)
            for block in ("norm1", "norm1_context")
        ]
        modulated = [
            self.modulate(x, chunks[0], chunks[1])
            for x, chunks in zip((video, text), encodings, strict=True)
        ]
        attn = prefix + ".attn"
        vid_qkv = self.qkv(modulated[0], attn, rotate=True)
        txt_qkv = self.qkv(modulated[1], attn, text_stream=True)
        joint = [ops.concat(g, [a, b], 0) for a, b in zip(vid_qkv, txt_qkv, strict=True)]
        output = self.attend(joint, mask)
        video_attn = ops.slice_axis(g, output, 0, 0, self.video_tokens)
        text_attn = ops.slice_axis(g, output, 0, self.video_tokens, int(text.shape[0]))
        return (
            self.dual_update(video, video_attn, encodings[0], attn + ".to_out.0", prefix + ".ff"),
            self.dual_update(
                text, text_attn, encodings[1], attn + ".to_add_out", prefix + ".ff_context"
            ),
        )

    def dual_update(self, x, attention, encoding, output: str, ff: str):
        g = self.g
        _, _, gate_a, shift_m, scale_m, gate_m = encoding
        x = ops.add(g, x, ops.mul(g, gate_a, self.linear(attention, output, self.hidden)))
        hidden = self.modulate(x, shift_m, scale_m)
        return ops.add(g, x, ops.mul(g, gate_m, self.mlp(hidden, ff, self.inner)))


def _reduce_sum(g, x, axis: int):
    return g.network.add_reduce(
        x, ops.trt.ReduceOperation.SUM, 1 << axis, keep_dims=True
    ).get_output(0)


def _attention_bias(g, keys, shape: tuple[int, ...]):
    bias = ops.mul_scalar(g, ops.add_scalar(g, keys, -1.0), -ops.MASKED_SCORE)
    return ops.reshape(g, bias, shape)


def _layer_mask(g, mask, index: int):
    """A copy of the additive attention ``mask`` that belongs to one attention layer.

    TensorRT 11.5 does not fuse attention layers that share one mask computed in the graph:
    the 121-frame default denoiser fails to build and shorter clips fall back to unfused
    softmax attention. Adding and subtracting the layer index keeps the values exact (0 and
    -1e9 in FP32) and gives every layer its own mask tensor.
    """
    offset = float(index + 1)
    return ops.sub(g, ops.add_scalar(g, mask, offset), ops.scalar(g, offset, mask))


def _time_features(graph, step):
    freqs = (10000 ** (-np.arange(128, dtype=np.float32) / 128))[None, :]
    scaled = ops.mul(graph, step, ops.constant(graph, freqs))
    features = [
        graph.network.add_unary(scaled, fn).get_output(0)
        for fn in (ops.trt.UnaryOperation.COS, ops.trt.UnaryOperation.SIN)
    ]
    return ops.cast(graph, ops.concat(graph, features, 1), graph.compute)


def _validate_unused_image_embedder(
    weights: dict[str, np.ndarray], image_dim: int, hidden: int
) -> None:
    take(weights, "image_embedder.norm_in.weight", (image_dim,))
    take(weights, "image_embedder.norm_in.bias", (image_dim,))
    take(weights, "image_embedder.linear_1.weight", (image_dim, image_dim))
    take(weights, "image_embedder.linear_1.bias", (image_dim,))
    take(weights, "image_embedder.linear_2.weight", (hidden, image_dim))
    take(weights, "image_embedder.linear_2.bias", (hidden,))
    take(weights, "image_embedder.norm_out.weight", (hidden,))
    take(weights, "image_embedder.norm_out.bias", (hidden,))


def build_denoiser(
    directory: Path,
    output: BinaryIO,
    *,
    frames: int,
    height: int,
    width: int,
    text_tokens: int,
    glyph_tokens: int,
    verbose: bool,
    compute=ops.BF16,
    quantization: str | None = None,
) -> None:
    c = read_json(directory / "config.json")
    validate_transformer_config(c)
    if min(frames, height, width, text_tokens, glyph_tokens) < 1:
        raise ValueError("HunyuanVideo 1.5 denoiser dimensions must be positive")

    weights = read_safetensors(directory)
    g = ops.create_graph(
        verbose=verbose, workspace_bytes=12 << 30, optimization_level=3, compute=compute
    )
    quant = None
    if quantization is not None:
        from .quantization import denoiser_quantization

        quant = denoiser_quantization(weights, c, quantization)
        quant.configure(g.config)
    model = Denoiser(g, weights, c, frames, height, width, quant)
    _validate_unused_image_embedder(weights, c["image_embed_dim"], model.hidden)
    cond_type = take(weights, "cond_type_embed.weight", (3, model.hidden))

    n = frames * height * width
    out_channels = c["out_channels"]
    in_channels = c["in_channels"]
    latents = g.network.add_input("latents", ops.FP32, (1, out_channels, frames, height, width))
    step = g.network.add_input("timestep", ops.FP32, (1, 1))
    text = g.network.add_input("text", ops.FP32, (text_tokens, c["text_embed_dim"]))
    glyph = g.network.add_input("glyph", ops.FP32, (glyph_tokens, c["text_embed_2_dim"]))
    text_mask = g.network.add_input("text_mask", ops.FP32, (text_tokens,))
    glyph_mask = g.network.add_input("glyph_mask", ops.FP32, (glyph_tokens,))

    time_encoding = _time_features(g, ops.cast(g, ops.cast(g, step, g.compute), ops.FP32))
    time = model.embed(time_encoding, "time_embed.timestep_embedder")

    text = model.refiner(
        ops.cast(g, text, g.compute), text_mask, time_encoding, c["num_refiner_layers"]
    )
    text = ops.add(g, text, ops.constant_compute(g, cond_type[0:1]))
    text = ops.mul(g, text, ops.cast(g, ops.reshape(g, text_mask, (text_tokens, 1)), g.compute))

    glyph = model.glyph(ops.cast(g, glyph, g.compute))
    glyph = ops.add(g, glyph, ops.constant_compute(g, cond_type[1:2]))
    glyph = ops.mul(g, glyph, ops.cast(g, ops.reshape(g, glyph_mask, (glyph_tokens, 1)), g.compute))

    # T2V image_embeds tokens are always masked out and contribute zero attention weight to all
    # valid tokens. Keeping [glyph, text] in original order is equivalent to valid-first packing
    # because no positional encoding is applied to the joint context stream.
    context = ops.concat(g, [glyph, text], 0)
    keys = ops.concat(g, [ops.constant(g, np.ones(n, np.float32)), glyph_mask, text_mask], 0)
    mask = _attention_bias(g, keys, (1, 1, 1, n + glyph_tokens + text_tokens))

    # T2V concatenates (out_channels + 1) zero channels onto latents before x_embedder.proj,
    # so slicing the 1x1x1 kernel to the first out_channels is mathematically identical.
    patch_weight = take(weights, "x_embedder.proj.weight", (model.hidden, in_channels, 1, 1, 1))
    patch_bias = take(weights, "x_embedder.proj.bias", (model.hidden,))
    tokens = ops.reshape(g, ops.transpose(g, latents, (0, 2, 3, 4, 1)), (n, out_channels))
    video = ops.linear(g, tokens, patch_weight[:, :out_channels, 0, 0, 0], patch_bias)

    for i in range(c["num_layers"]):
        video, context = model.dual(video, context, time, _layer_mask(g, mask, i), i)

    scale, shift = model.chunks(
        model.linear(ops.silu(g, time), "norm_out.linear", 2 * model.hidden), 2
    )
    video = model.linear(model.modulate(video, shift, scale), "proj_out", out_channels)
    video = ops.transpose(
        g, ops.reshape(g, video, (1, frames, height, width, out_channels)), (0, 4, 1, 2, 3)
    )
    noise = ops.cast(g, video, ops.FP32)
    noise.name = "noise"
    g.network.mark_output(noise)
    write_plan(output, ops.serialize(g, "denoiser"))
