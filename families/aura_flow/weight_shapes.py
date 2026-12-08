# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Required tensors for the three AuraFlow engines, in checkpoint layout."""

from .checkpoint import Checkpoint

Shape = tuple[int, ...]
Shapes = dict[str, Shape]


def _linear(shapes: Shapes, prefix: str, output: int, width: int, *, bias: bool = False) -> None:
    shapes[f"{prefix}.weight"] = (output, width)
    if bias:
        shapes[f"{prefix}.bias"] = (output,)


def _convolution(shapes: Shapes, prefix: str, output: int, width: int, kernel: int) -> None:
    shapes[f"{prefix}.weight"] = (output, width, kernel, kernel)
    shapes[f"{prefix}.bias"] = (output,)


def _affine(shapes: Shapes, prefix: str, width: int) -> None:
    shapes[f"{prefix}.weight"] = (width,)
    shapes[f"{prefix}.bias"] = (width,)


def _norm_ff(shapes: Shapes, norm: str, ff: str, width: int, hidden: int) -> None:
    _linear(shapes, f"{norm}.linear", width * 6, width)
    _linear(shapes, f"{ff}.linear_1", hidden, width)
    _linear(shapes, f"{ff}.linear_2", hidden, width)
    _linear(shapes, f"{ff}.out_projection", width, hidden)


def denoiser_shapes(checkpoint: Checkpoint) -> Shapes:
    config = checkpoint.denoiser
    width = config.width
    patch_channels = config.channels * config.patch_size**2
    shapes: Shapes = {
        "pos_embed.pos_embed": (1, config.positions, width),
        "register_tokens": (1, 8, width),
    }
    _linear(shapes, "pos_embed.proj", width, patch_channels, bias=True)
    _linear(shapes, "context_embedder", width, config.context_dim)
    _linear(shapes, "time_step_proj.linear_1", width, 256, bias=True)
    _linear(shapes, "time_step_proj.linear_2", width, width, bias=True)
    _linear(shapes, "norm_out.linear", width * 2, width)
    _linear(shapes, "proj_out", patch_channels, width)
    hidden = (width * 8 // 3 + 255) // 256 * 256
    for block, count in (
        ("joint_transformer_blocks", config.joint_layers),
        ("single_transformer_blocks", config.single_layers),
    ):
        for index in range(count):
            name = f"{block}.{index}"
            _norm_ff(shapes, f"{name}.norm1", f"{name}.ff", width, hidden)
            for suffix in ("to_q", "to_k", "to_v", "to_out.0"):
                _linear(shapes, f"{name}.attn.{suffix}", width, width)
            if block == "joint_transformer_blocks":
                _norm_ff(shapes, f"{name}.norm1_context", f"{name}.ff_context", width, hidden)
                for suffix in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
                    _linear(shapes, f"{name}.attn.{suffix}", width, width)
    return shapes


def encoder_shapes(checkpoint: Checkpoint) -> Shapes:
    config = checkpoint.encoder
    width = config.width
    attention_width = config.heads * config.head_dim
    shapes: Shapes = {
        "shared.weight": (config.vocabulary, width),
        "encoder.final_layer_norm.weight": (width,),
    }
    for index in range(config.layers):
        name = f"encoder.block.{index}.layer"
        attention = f"{name}.0.SelfAttention"
        shapes[f"{attention}.relative_attention_bias.weight"] = (config.relative_buckets, config.heads)
        shapes[f"{name}.0.layer_norm.weight"] = (width,)
        for suffix in ("q", "k", "v"):
            _linear(shapes, f"{attention}.{suffix}", attention_width, width)
        _linear(shapes, f"{attention}.o", width, attention_width)
        shapes[f"{name}.1.layer_norm.weight"] = (width,)
        ff = f"{name}.1.DenseReluDense"
        for suffix in ("wi_0", "wi_1"):
            _linear(shapes, f"{ff}.{suffix}", config.feed_forward, width)
        _linear(shapes, f"{ff}.wo", width, config.feed_forward)
    return shapes


def _resnet(shapes: Shapes, name: str, input_channels: int, output_channels: int) -> None:
    _affine(shapes, f"{name}.norm1", input_channels)
    _affine(shapes, f"{name}.norm2", output_channels)
    _convolution(shapes, f"{name}.conv1", output_channels, input_channels, 3)
    _convolution(shapes, f"{name}.conv2", output_channels, output_channels, 3)
    if input_channels != output_channels:
        _convolution(shapes, f"{name}.conv_shortcut", output_channels, input_channels, 1)


def decoder_shapes(checkpoint: Checkpoint) -> Shapes:
    config = checkpoint.decoder
    channels = config.block_channels[-1]
    shapes: Shapes = {}
    _convolution(shapes, "post_quant_conv", config.channels, config.channels, 1)
    _convolution(shapes, "decoder.conv_in", channels, config.channels, 3)
    _resnet(shapes, "decoder.mid_block.resnets.0", channels, channels)
    _resnet(shapes, "decoder.mid_block.resnets.1", channels, channels)
    attention = "decoder.mid_block.attentions.0"
    _affine(shapes, f"{attention}.group_norm", channels)
    for suffix in ("to_q", "to_k", "to_v", "to_out.0"):
        _linear(shapes, f"{attention}.{suffix}", channels, channels, bias=True)
    for index, output_channels in enumerate(reversed(config.block_channels)):
        name = f"decoder.up_blocks.{index}"
        for layer in range(config.layers_per_block + 1):
            _resnet(shapes, f"{name}.resnets.{layer}", channels, output_channels)
            channels = output_channels
        if index + 1 < len(config.block_channels):
            _convolution(shapes, f"{name}.upsamplers.0.conv", channels, channels, 3)
    _affine(shapes, "decoder.conv_norm_out", channels)
    _convolution(shapes, "decoder.conv_out", 3, channels, 3)
    return shapes
