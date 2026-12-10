# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 TensorRT engine for CogView4's ``AutoencoderKL`` VAE decoder.

Matches ``diffusers.AutoencoderKL`` with ``use_post_quant_conv=False``,
``mid_block_add_attention=False``, and ``latents / scaling_factor`` baked at the input.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .config import VaeConfig
from .trt_ops import FP32, Graph
from .weights import load_safetensors, take


def expected_vae_decoder_tensors(config: VaeConfig) -> dict[str, tuple[int, ...]]:
    rev_channels = list(reversed(config.block_out_channels))
    top_c = rev_channels[0]
    bot_c = rev_channels[-1]
    expected: dict[str, tuple[int, ...]] = {
        "decoder.conv_in.weight": (top_c, config.latent_channels, 3, 3),
        "decoder.conv_in.bias": (top_c,),
        "decoder.conv_norm_out.weight": (bot_c,),
        "decoder.conv_norm_out.bias": (bot_c,),
        "decoder.conv_out.weight": (config.out_channels, bot_c, 3, 3),
        "decoder.conv_out.bias": (config.out_channels,),
    }
    for r in range(2):
        p = f"decoder.mid_block.resnets.{r}"
        expected[f"{p}.norm1.weight"] = (top_c,)
        expected[f"{p}.norm1.bias"] = (top_c,)
        expected[f"{p}.conv1.weight"] = (top_c, top_c, 3, 3)
        expected[f"{p}.conv1.bias"] = (top_c,)
        expected[f"{p}.norm2.weight"] = (top_c,)
        expected[f"{p}.norm2.bias"] = (top_c,)
        expected[f"{p}.conv2.weight"] = (top_c, top_c, 3, 3)
        expected[f"{p}.conv2.bias"] = (top_c,)

    out_c = top_c
    for block_idx, target_c in enumerate(rev_channels):
        prev_c = out_c
        out_c = target_c
        for r in range(config.layers_per_block + 1):
            in_c = prev_c if r == 0 else out_c
            p = f"decoder.up_blocks.{block_idx}.resnets.{r}"
            expected[f"{p}.norm1.weight"] = (in_c,)
            expected[f"{p}.norm1.bias"] = (in_c,)
            expected[f"{p}.conv1.weight"] = (out_c, in_c, 3, 3)
            expected[f"{p}.conv1.bias"] = (out_c,)
            expected[f"{p}.norm2.weight"] = (out_c,)
            expected[f"{p}.norm2.bias"] = (out_c,)
            expected[f"{p}.conv2.weight"] = (out_c, out_c, 3, 3)
            expected[f"{p}.conv2.bias"] = (out_c,)
            if in_c != out_c:
                expected[f"{p}.conv_shortcut.weight"] = (out_c, in_c, 1, 1)
                expected[f"{p}.conv_shortcut.bias"] = (out_c,)
        if block_idx < len(rev_channels) - 1:
            up_p = f"decoder.up_blocks.{block_idx}.upsamplers.0.conv"
            expected[f"{up_p}.weight"] = (out_c, out_c, 3, 3)
            expected[f"{up_p}.bias"] = (out_c,)
    return expected


def load_vae_decoder_weights(
    vae_dir: Path,
    config: VaeConfig,
    *,
    root_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    return load_safetensors(
        vae_dir, expected=expected_vae_decoder_tensors(config), root_dir=root_dir
    )


def _resnet_block(
    graph: Graph,
    x: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    in_c: int,
    out_c: int,
    num_groups: int,
) -> trt.ITensor:
    h = trt_ops.group_norm(
        graph,
        x,
        take(weights, f"{prefix}.norm1.weight", (in_c,)),
        take(weights, f"{prefix}.norm1.bias", (in_c,)),
        num_groups=num_groups,
        eps=1e-6,
    )
    h = trt_ops.silu(graph, h)
    h = trt_ops.conv2d(
        graph,
        h,
        take(weights, f"{prefix}.conv1.weight", (out_c, in_c, 3, 3)),
        take(weights, f"{prefix}.conv1.bias", (out_c,)),
        padding=1,
    )
    h = trt_ops.group_norm(
        graph,
        h,
        take(weights, f"{prefix}.norm2.weight", (out_c,)),
        take(weights, f"{prefix}.norm2.bias", (out_c,)),
        num_groups=num_groups,
        eps=1e-6,
    )
    h = trt_ops.silu(graph, h)
    h = trt_ops.conv2d(
        graph,
        h,
        take(weights, f"{prefix}.conv2.weight", (out_c, out_c, 3, 3)),
        take(weights, f"{prefix}.conv2.bias", (out_c,)),
        padding=1,
    )
    shortcut = x
    if in_c != out_c:
        shortcut = trt_ops.conv2d(
            graph,
            x,
            take(weights, f"{prefix}.conv_shortcut.weight", (out_c, in_c, 1, 1)),
            take(weights, f"{prefix}.conv_shortcut.bias", (out_c,)),
            padding=0,
        )
    return trt_ops.add(graph, shortcut, h)


def build_vae_decoder_plan(
    config: VaeConfig,
    weights: dict[str, np.ndarray],
    destination: BinaryIO,
    *,
    latent_height: int,
    latent_width: int,
    verbose: bool,
) -> None:
    """Build and stream the FP32 VAE decoder engine to ``destination``."""
    graph = trt_ops.create_graph(verbose=verbose, compute=FP32)

    latents = graph.network.add_input(
        "latents", FP32, (1, config.latent_channels, latent_height, latent_width)
    )
    x = latents
    if config.scaling_factor != 1.0:
        inv_scale = float(np.float32(1.0 / config.scaling_factor))
        if not np.isfinite(inv_scale) or inv_scale <= 0.0:
            raise ValueError(
                f"vae scaling_factor={config.scaling_factor} produces non-finite float32 reciprocal"
            )
        x = trt_ops.mul_scalar(graph, x, inv_scale)

    rev_channels = list(reversed(config.block_out_channels))
    top_c = rev_channels[0]
    bot_c = rev_channels[-1]

    x = trt_ops.conv2d(
        graph,
        x,
        take(weights, "decoder.conv_in.weight", (top_c, config.latent_channels, 3, 3)),
        take(weights, "decoder.conv_in.bias", (top_c,)),
        padding=1,
    )
    for r in range(2):
        x = _resnet_block(
            graph,
            x,
            weights,
            f"decoder.mid_block.resnets.{r}",
            top_c,
            top_c,
            config.norm_num_groups,
        )

    out_c = top_c
    for block_idx, target_c in enumerate(rev_channels):
        prev_c = out_c
        out_c = target_c
        for r in range(config.layers_per_block + 1):
            in_c = prev_c if r == 0 else out_c
            x = _resnet_block(
                graph,
                x,
                weights,
                f"decoder.up_blocks.{block_idx}.resnets.{r}",
                in_c,
                out_c,
                config.norm_num_groups,
            )
        if block_idx < len(rev_channels) - 1:
            x = trt_ops.upsample_nearest_2x(graph, x)
            x = trt_ops.conv2d(
                graph,
                x,
                take(
                    weights,
                    f"decoder.up_blocks.{block_idx}.upsamplers.0.conv.weight",
                    (out_c, out_c, 3, 3),
                ),
                take(weights, f"decoder.up_blocks.{block_idx}.upsamplers.0.conv.bias", (out_c,)),
                padding=1,
            )

    x = trt_ops.group_norm(
        graph,
        x,
        take(weights, "decoder.conv_norm_out.weight", (bot_c,)),
        take(weights, "decoder.conv_norm_out.bias", (bot_c,)),
        num_groups=config.norm_num_groups,
        eps=1e-6,
    )
    x = trt_ops.silu(graph, x)
    image = trt_ops.conv2d(
        graph,
        x,
        take(weights, "decoder.conv_out.weight", (config.out_channels, bot_c, 3, 3)),
        take(weights, "decoder.conv_out.bias", (config.out_channels,)),
        padding=1,
    )
    image = trt_ops.cast(graph, image, FP32)
    image.name = "image"
    graph.network.mark_output(image)
    trt_ops.write_plan(graph, "vae_decoder", destination)
