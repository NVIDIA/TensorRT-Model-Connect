# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed JoyImage double-stream denoiser for one source image."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops as ops
from .rope import rotary_angles
from .weights import finite_number, positive_int, read_json, read_safetensors, take


@dataclass(frozen=True)
class DenoiserConfig:
    channels: int
    hidden: int
    heads: int
    text_dim: int
    mlp_dim: int
    layers: int
    rotary_dims: tuple[int, int, int]
    theta: float

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


def load_config(directory: Path) -> DenoiserConfig:
    raw = read_json(directory / "config.json")
    if raw.get("_class_name") != "JoyImageEditTransformer3DModel":
        raise ValueError("expected the base JoyImage editing transformer")
    if raw.get("patch_size") != [1, 2, 2] or raw.get("rope_type") != "rope":
        raise ValueError("JoyImage requires 1x2x2 patches and image-only rotary embeddings")
    channels = positive_int(raw["in_channels"], "in_channels", 128)
    output = raw.get("out_channels")
    if output is not None and positive_int(output, "out_channels", 128) != channels:
        raise ValueError("JoyImage requires equal input and output latent channels")
    hidden = positive_int(raw["hidden_size"], "hidden_size")
    heads = positive_int(raw["num_attention_heads"], "num_attention_heads")
    rotary_dims = tuple(positive_int(value, "rope_dim_list") for value in raw["rope_dim_list"])
    if (
        hidden <= 0
        or heads <= 0
        or hidden % heads
        or len(rotary_dims) != 3
        or any(dim <= 0 or dim % 2 for dim in rotary_dims)
        or sum(rotary_dims) != hidden // heads
    ):
        raise ValueError("invalid JoyImage attention dimensions")
    return DenoiserConfig(
        channels=channels,
        hidden=hidden,
        heads=heads,
        text_dim=positive_int(raw["text_dim"], "text_dim", 16384),
        mlp_dim=positive_int(
            int(hidden * finite_number(raw["mlp_width_ratio"], "mlp_width_ratio", positive=True)),
            "mlp_dim",
        ),
        layers=positive_int(raw["num_layers"], "num_layers"),
        rotary_dims=rotary_dims,
        theta=finite_number(raw["theta"], "theta", positive=True),
    )


def _linear(graph, x, weights, name, out_features, fp8_scales=None):
    weight = take(weights, name + ".weight", (out_features, int(x.shape[-1])))
    bias = take(weights, name + ".bias", (out_features,))
    if fp8_scales and name in fp8_scales:
        return ops.linear_fp8(graph, x, weight, bias, fp8_scales[name])
    return ops.linear(graph, x, weight, bias)


def _conditioning(graph, config, weights, timestep, text):
    hidden = config.hidden
    freq = np.exp(-np.log(10000.0) * np.arange(128, dtype=np.float32) / 128).astype(np.float32)
    args = ops.mul(graph, ops.reshape(graph, timestep, (1, 1)), ops.constant(graph, freq[None]))
    cos = graph.network.add_unary(args, trt.UnaryOperation.COS).get_output(0)
    sin = graph.network.add_unary(args, trt.UnaryOperation.SIN).get_output(0)
    emb = ops.concat(graph, [cos, sin], 1)
    prefix = "condition_embedder"
    emb = _linear(graph, emb, weights, prefix + ".time_embedder.linear_1", hidden)
    emb = _linear(graph, ops.silu(graph, emb), weights, prefix + ".time_embedder.linear_2", hidden)
    emb = _linear(graph, ops.silu(graph, emb), weights, prefix + ".time_proj", 6 * hidden)
    text = _linear(graph, text, weights, prefix + ".text_embedder.linear_1", hidden)
    text = ops.gelu_tanh(graph, text)
    text = _linear(graph, text, weights, prefix + ".text_embedder.linear_2", hidden)
    return ops.reshape(graph, emb, (1, 6, hidden)), text


def _modulation(graph, config, weights, name, emb):
    table = take(weights, name + ".modulate_table", (1, 6, config.hidden))
    values = ops.add(graph, emb, ops.constant_compute(graph, table))
    return tuple(ops.slice_axis(graph, values, 1, index, 1) for index in range(6))


def _normalize_and_modulate(graph, x, shift, scale):
    x = ops.layer_norm(graph, x, 1.0e-6)
    return ops.add(graph, ops.mul(graph, x, ops.add_scalar(graph, scale, 1.0)), shift)


def _rotate(graph, value, cos, sin):
    batch, seq, heads, width = ops.shape_of(value)
    value = ops.cast(graph, value, ops.FP32)
    even = ops.slice_axis(graph, value, 3, 0, width // 2, stride=2)
    odd = ops.slice_axis(graph, value, 3, 1, width // 2, stride=2)
    real = ops.sub(graph, ops.mul(graph, even, cos), ops.mul(graph, odd, sin))
    imag = ops.add(graph, ops.mul(graph, even, sin), ops.mul(graph, odd, cos))
    component_shape = (batch, seq, heads, width // 2, 1)
    paired = ops.concat(graph, [ops.reshape(graph, t, component_shape) for t in (real, imag)], 4)
    return ops.cast(graph, ops.reshape(graph, paired, (batch, seq, heads, width)), graph.compute)


def _project_attention(graph, config, weights, name, stream, spatial_rotary, fp8_scales):
    hidden = config.hidden
    qkv = _linear(graph, stream, weights, name + "_qkv", 3 * hidden, fp8_scales)
    shape = (1, int(stream.shape[1]), config.heads, config.head_dim)
    query, key, value = (
        ops.reshape(graph, ops.slice_axis(graph, qkv, 2, i * hidden, hidden), shape)
        for i in range(3)
    )
    query = ops.rms_norm(
        graph, query, take(weights, name + "_q_norm.weight", (config.head_dim,)), 1.0e-6
    )
    key = ops.rms_norm(
        graph, key, take(weights, name + "_k_norm.weight", (config.head_dim,)), 1.0e-6
    )
    if spatial_rotary is not None:
        query = _rotate(graph, query, *spatial_rotary)
        key = _rotate(graph, key, *spatial_rotary)
    return query, key, value


def _block(graph, config, weights, name, image, text, emb, spatial_rotary, mask, fp8_scales):
    attention = name + ".attn"
    im = _modulation(graph, config, weights, name + ".img_mod", emb)
    tm = _modulation(graph, config, weights, name + ".txt_mod", emb)
    image_qkv = _project_attention(
        graph,
        config,
        weights,
        attention + ".img_attn",
        _normalize_and_modulate(graph, image, *im[:2]),
        spatial_rotary,
        fp8_scales,
    )
    text_qkv = _project_attention(
        graph,
        config,
        weights,
        attention + ".txt_attn",
        _normalize_and_modulate(graph, text, *tm[:2]),
        None,
        fp8_scales,
    )
    joint = [
        ops.transpose(graph, ops.concat(graph, [iv, tv], 1), (0, 2, 1, 3))
        for iv, tv in zip(image_qkv, text_qkv, strict=True)
    ]
    image_count = int(image.shape[1])
    text_count = int(text.shape[1])
    attended = ops.attention(graph, *joint, mask=mask)
    attended = ops.reshape(
        graph,
        ops.transpose(graph, attended, (0, 2, 1, 3)),
        (1, image_count + text_count, config.hidden),
    )
    updated = []
    streams = (
        ("img", image, im, 0, image_count),
        ("txt", text, tm, image_count, text_count),
    )
    for stream_name, stream, mod, offset, length in streams:
        projected = _linear(
            graph,
            ops.slice_axis(graph, attended, 1, offset, length),
            weights,
            f"{attention}.{stream_name}_attn_proj",
            config.hidden,
            fp8_scales,
        )
        stream = ops.add(graph, stream, ops.mul(graph, projected, mod[2]))
        ffn = _normalize_and_modulate(graph, stream, mod[3], mod[4])
        ffn = _linear(
            graph,
            ffn,
            weights,
            f"{name}.{stream_name}_mlp.net.0.proj",
            config.mlp_dim,
            fp8_scales,
        )
        ffn = _linear(
            graph,
            ops.gelu_tanh(graph, ffn),
            weights,
            f"{name}.{stream_name}_mlp.net.2",
            config.hidden,
            fp8_scales,
        )
        updated.append(ops.add(graph, stream, ops.mul(graph, ffn, mod[5])))
    return tuple(updated)


def _text_mask(graph, text_length, image_tokens, text_tokens):
    """Boolean key mask: every image token and the first ``text_length`` text tokens."""
    offsets = ops.constant(graph, np.arange(text_tokens, dtype=np.int32))
    text_mask = graph.network.add_elementwise(
        offsets, text_length, trt.ElementWiseOperation.LESS
    ).get_output(0)
    image_mask = ops.constant(graph, np.ones(image_tokens, dtype=np.bool_))
    return ops.reshape(
        graph,
        ops.concat(graph, [image_mask, text_mask], 0),
        (1, 1, 1, image_tokens + text_tokens),
    )


def build_plan(
    directory: Path,
    config: DenoiserConfig,
    output: BinaryIO,
    *,
    latent_height: int,
    latent_width: int,
    text_tokens: int,
    verbose: bool,
    fp8_scales: dict[str, float] | None = None,
) -> None:
    """Read `[target, reference]` CHW latents and return target-only CHW velocity.

    ``fp8_scales`` maps projection names to static activation scales; those projections run
    as FP8 GEMMs (see ``quantization.py``).
    """
    patch_h, patch_w = latent_height // 2, latent_width // 2
    image_tokens = 2 * patch_h * patch_w
    channels = config.channels
    graph = ops.create_graph(verbose=verbose, workspace_bytes=8 << 30, optimization_level=3)
    if fp8_scales:
        # Keep kernel names in the plan so the FP8 GEMMs can be checked with the inspector.
        graph.config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    network = graph.network
    latent = network.add_input("latents", ops.FP32, (2, channels, latent_height, latent_width))
    timestep = network.add_input("timestep", ops.FP32, (1,))
    text = network.add_input("text_hidden", ops.FP32, (1, text_tokens, config.text_dim))
    text_length = network.add_input("text_length", trt.int32, (1,))
    weights = read_safetensors(directory)

    # Conv3d with no temporal overlap is a matrix projection of each Cx2x2 patch.
    patch = ops.reshape(graph, latent, (2, channels, patch_h, 2, patch_w, 2))
    patch = ops.transpose(graph, patch, (0, 2, 4, 1, 3, 5))
    patch = ops.reshape(graph, patch, (1, image_tokens, channels * 4))
    image = ops.linear(
        graph,
        patch,
        take(weights, "img_in.weight", (config.hidden, channels, 1, 2, 2)).reshape(
            config.hidden, -1
        ),
        take(weights, "img_in.bias", (config.hidden,)),
    )
    emb, text = _conditioning(graph, config, weights, timestep, text)
    angles = rotary_angles(2, patch_h, patch_w, config.rotary_dims, config.theta)
    spatial_rotary = tuple(
        ops.constant(graph, func(angles).reshape(1, image_tokens, 1, -1))
        for func in (np.cos, np.sin)
    )
    for index in range(config.layers):
        # One mask per block: TensorRT 11.5 failed to compile the denoiser when all 40
        # attention layers shared one boolean mask tensor.
        mask = _text_mask(graph, text_length, image_tokens, text_tokens)
        image, text = _block(
            graph,
            config,
            weights,
            f"double_blocks.{index}",
            image,
            text,
            emb,
            spatial_rotary,
            mask,
            fp8_scales,
        )
    image = ops.slice_axis(graph, image, 1, 0, image_tokens // 2)
    velocity = _linear(
        graph, ops.layer_norm(graph, image, 1.0e-6), weights, "proj_out", 4 * channels
    )
    velocity = ops.reshape(graph, velocity, (patch_h, patch_w, 2, 2, channels))
    velocity = ops.reshape(
        graph,
        ops.transpose(graph, velocity, (4, 0, 2, 1, 3)),
        (channels, latent_height, latent_width),
    )
    velocity = ops.cast(graph, velocity, ops.FP32)
    velocity.name = "velocity"
    network.mark_output(velocity)
    output.write(memoryview(ops.serialize(graph, "denoiser")))
