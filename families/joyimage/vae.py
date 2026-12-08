# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-frame Wan 2.1 VAE encoder and decoder."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops as ops
from .weights import finite_number, positive_int, read_json, read_safetensors, take


@dataclass(frozen=True)
class VaeConfig:
    base_dim: int
    decoder_base_dim: int
    z_dim: int
    dim_mult: tuple[int, ...]
    num_res_blocks: int
    spatial_scale: int
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]


def load_config(directory: Path) -> VaeConfig:
    raw = read_json(directory / "config.json")
    if (
        raw.get("_class_name") != "AutoencoderKLWan"
        or raw.get("is_residual")
        or raw.get("patch_size") is not None
        or raw.get("attn_scales")
        or raw.get("in_channels") != 3
        or raw.get("out_channels") != 3
    ):
        raise ValueError("JoyImage requires the unpatched RGB Wan 2.1 VAE")
    latent_channels = positive_int(raw["z_dim"], "z_dim", 128)
    means = tuple(finite_number(x, "latents_mean") for x in raw["latents_mean"])
    stds = tuple(finite_number(x, "latents_std", positive=True) for x in raw["latents_std"])
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        represented_means = ops.bf16_array(np.asarray(means, dtype=np.float32))
        represented_stds = ops.bf16_array(np.asarray(stds, dtype=np.float32))
        inverse_stds = ops.bf16_array(np.reciprocal(represented_stds.astype(np.float32)))
    if (
        len(means) != latent_channels
        or len(stds) != latent_channels
        or not np.isfinite(represented_means).all()
        or not np.isfinite(represented_stds).all()
        or not np.isfinite(inverse_stds).all()
        or not (represented_stds > 0).all()
    ):
        raise ValueError("invalid Wan VAE latent statistics")
    dim_mult = tuple(positive_int(x, "dim_mult") for x in raw["dim_mult"])
    scale = positive_int(raw["scale_factor_spatial"], "scale_factor_spatial", 32)
    if not dim_mult or scale != 2 ** (len(dim_mult) - 1):
        raise ValueError("Wan VAE spatial scale does not match its convolution stages")
    base_dim = positive_int(raw["base_dim"], "base_dim")
    decoder_dim = raw.get("decoder_base_dim")
    return VaeConfig(
        base_dim,
        base_dim if decoder_dim is None else positive_int(decoder_dim, "decoder_base_dim"),
        latent_channels,
        dim_mult,
        positive_int(raw["num_res_blocks"], "num_res_blocks"),
        scale,
        means,
        stds,
    )


def _conv(graph, x, weights, name, channels, *, stride=1):
    weight = weights[name + ".weight"]
    if weight.ndim == 5:
        # The causal kernel's past-frame taps see zeros for a one-frame request.
        weight = weight[:, :, -1, :, :]
    if weight.ndim != 4 or weight.shape[:2] != (channels, int(x.shape[1])):
        raise ValueError(f"unexpected Wan VAE convolution shape for {name}: {weight.shape}")
    bias = take(weights, name + ".bias", (channels,))
    if stride == 2:
        return ops.conv2d(graph, x, weight, bias, stride=2, post_padding=1)
    return ops.conv2d(graph, x, weight, bias, padding=weight.shape[-1] // 2)


def _norm(graph, x, weights, name):
    channels = int(x.shape[1])
    gamma = weights[name + ".gamma"]
    if gamma.size != channels or gamma.shape[0] != channels:
        raise ValueError(f"unexpected Wan VAE norm shape for {name}: {gamma.shape}")
    values = ops.cast(graph, x, ops.FP32)
    values, scale = ops.norm_scale(graph, values, 2)
    squares = ops.mul(graph, values, values)
    total = graph.network.add_reduce(squares, trt.ReduceOperation.SUM, 2, True).get_output(0)
    length = graph.network.add_unary(total, trt.UnaryOperation.SQRT).get_output(0)
    safe = graph.network.add_elementwise(
        length,
        ops.div(graph, ops.scalar(graph, 1.0e-12, scale), scale),
        trt.ElementWiseOperation.MAX,
    ).get_output(0)
    unit = ops.div(graph, values, safe)
    unit = ops.cast(graph, unit, graph.compute)
    scaled = ops.cast(
        graph,
        ops.mul_scalar(graph, ops.cast(graph, unit, ops.FP32), np.sqrt(channels)),
        graph.compute,
    )
    return ops.mul(graph, scaled, ops.constant_compute(graph, gamma.reshape(1, channels, 1, 1)))


def _resnet(graph, x, weights, name, channels):
    residual = x
    x = _conv(
        graph,
        ops.silu(graph, _norm(graph, x, weights, name + ".norm1")),
        weights,
        name + ".conv1",
        channels,
    )
    x = _conv(
        graph,
        ops.silu(graph, _norm(graph, x, weights, name + ".norm2")),
        weights,
        name + ".conv2",
        channels,
    )
    if int(residual.shape[1]) != channels:
        residual = _conv(graph, residual, weights, name + ".conv_shortcut", channels)
    return ops.add(graph, x, residual)


def _middle(graph, x, weights, prefix):
    channels, height, width = ops.shape_of(x)[1:]
    x = _resnet(graph, x, weights, prefix + ".resnets.0", channels)
    attention = prefix + ".attentions.0"
    normalized = _norm(graph, x, weights, attention + ".norm")
    qkv = _conv(graph, normalized, weights, attention + ".to_qkv", 3 * channels)
    qkv = ops.transpose(
        graph, ops.reshape(graph, qkv, (1, 1, 3 * channels, height * width)), (0, 1, 3, 2)
    )
    q, k, v = (ops.slice_axis(graph, qkv, 3, i * channels, channels) for i in range(3))
    attended = spatial_attention(graph, q, k, v)
    attended = ops.reshape(
        graph, ops.transpose(graph, attended, (0, 1, 3, 2)), (1, channels, height, width)
    )
    x = ops.add(graph, x, _conv(graph, attended, weights, attention + ".proj", channels))
    return _resnet(graph, x, weights, prefix + ".resnets.1", channels)


def spatial_attention(graph, q, k, v):
    """Keep the nonstandard single-head Wan softmax and both reductions in FP32."""
    width = int(q.shape[-1])
    q, k, v = (ops.cast(graph, value, ops.FP32) for value in (q, k, v))
    q = ops.mul_scalar(graph, q, 1.0 / np.sqrt(width))
    mm = graph.network.add_matrix_multiply
    none = trt.MatrixOperation.NONE
    scores = mm(q, none, k, trt.MatrixOperation.TRANSPOSE).get_output(0)
    softmax = graph.network.add_softmax(scores)
    softmax.axes = 1 << (len(scores.shape) - 1)
    result = mm(softmax.get_output(0), none, v, none).get_output(0)
    return ops.cast(graph, result, graph.compute)


def _head(graph, x, weights, name, channels):
    return _conv(
        graph,
        ops.silu(graph, _norm(graph, x, weights, name + ".norm_out")),
        weights,
        name + ".conv_out",
        channels,
    )


def _encode(graph, x, weights, config):
    x = _conv(graph, x, weights, "encoder.conv_in", config.base_dim)
    stage = 0
    for level, multiplier in enumerate(config.dim_mult):
        channels = config.base_dim * multiplier
        for _ in range(config.num_res_blocks):
            x = _resnet(graph, x, weights, f"encoder.down_blocks.{stage}", channels)
            stage += 1
        if level + 1 < len(config.dim_mult):
            # The first frame bypasses the temporal resampler in both VAE directions.
            x = _conv(
                graph, x, weights, f"encoder.down_blocks.{stage}.resample.1", channels, stride=2
            )
            stage += 1
    x = _middle(graph, x, weights, "encoder.mid_block")
    x = _head(graph, x, weights, "encoder", config.z_dim * 2)
    return _conv(graph, x, weights, "quant_conv", config.z_dim * 2)


def _decode(graph, x, weights, config):
    x = _conv(graph, x, weights, "post_quant_conv", config.z_dim)
    x = _conv(graph, x, weights, "decoder.conv_in", config.decoder_base_dim * config.dim_mult[-1])
    x = _middle(graph, x, weights, "decoder.mid_block")
    for level, multiplier in enumerate(reversed(config.dim_mult)):
        channels = config.decoder_base_dim * multiplier
        name = f"decoder.up_blocks.{level}"
        for index in range(config.num_res_blocks + 1):
            x = _resnet(graph, x, weights, f"{name}.resnets.{index}", channels)
        if level + 1 < len(config.dim_mult):
            x = _conv(
                graph,
                ops.upsample_nearest_2x(graph, x),
                weights,
                name + ".upsamplers.0.resample.1",
                channels // 2,
            )
    return ops.clamp(graph, _head(graph, x, weights, "decoder", 3), -1.0, 1.0)


def build_plans(
    directory: Path,
    config: VaeConfig,
    writer,
    *,
    height: int,
    width: int,
    verbose: bool,
) -> None:
    for kind in ("encoder", "decoder"):
        with writer.open_section(f"vae_{kind}.plan") as output:
            _build_plan(directory, config, output, kind, height, width, verbose)


def _build_plan(
    directory: Path,
    config: VaeConfig,
    output: BinaryIO,
    kind: str,
    height: int,
    width: int,
    verbose: bool,
) -> None:
    graph = ops.create_graph(verbose=verbose, workspace_bytes=4 << 30, optimization_level=3)
    if kind == "encoder":
        weights = read_safetensors(directory, ("encoder.", "quant_conv."))
        x = graph.network.add_input("image", ops.FP32, (1, 3, height, width))
        result = _encode(graph, x, weights, config)
        name = "moments"
    else:
        weights = read_safetensors(directory, ("decoder.", "post_quant_conv."))
        x = graph.network.add_input(
            "latents",
            ops.FP32,
            (1, config.z_dim, height // config.spatial_scale, width // config.spatial_scale),
        )
        result = _decode(graph, x, weights, config)
        name = "image"
    result = ops.cast(graph, result, ops.FP32)
    result.name = name
    graph.network.mark_output(result)
    output.write(memoryview(ops.serialize(graph, f"Wan VAE {kind}")))
