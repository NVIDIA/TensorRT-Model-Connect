# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact shapes for the FP32 Nougat-base checkpoint."""

from .config import Decoder, Encoder


def tensor_shapes(enc: Encoder, dec: Decoder) -> dict[str, tuple[int, ...]]:
    shapes = {}

    def affine(prefix, output, input_width=None, *, bias=True):
        shapes[f"{prefix}.weight"] = (output,) if input_width is None else (output, input_width)
        if bias:
            shapes[f"{prefix}.bias"] = (output,)

    prefix = "encoder.embeddings"
    width = enc.width_first
    shapes[f"{prefix}.patch_embeddings.projection.weight"] = (
        width,
        3,
        enc.patch_size,
        enc.patch_size,
    )
    shapes[f"{prefix}.patch_embeddings.projection.bias"] = (width,)
    affine(f"{prefix}.norm", width)
    for stage, (depth, heads) in enumerate(zip(enc.depths, enc.heads, strict=True)):
        prefix = f"encoder.encoder.layers.{stage}"
        for block in range(depth):
            layer = f"{prefix}.blocks.{block}"
            self_attn = f"{layer}.attention.self"
            affine(f"{layer}.layernorm_before", width)
            affine(f"{layer}.layernorm_after", width)
            for projection in ("query", "key", "value"):
                affine(f"{self_attn}.{projection}", width, width)
            shapes[f"{self_attn}.relative_position_bias_table"] = ((2 * enc.window - 1) ** 2, heads)
            shapes[f"{self_attn}.relative_position_index"] = (enc.window**2, enc.window**2)
            affine(f"{layer}.attention.output.dense", width, width)
            affine(f"{layer}.intermediate.dense", 4 * width, width)
            affine(f"{layer}.output.dense", width, 4 * width)
        if stage + 1 < len(enc.depths):
            affine(f"{prefix}.downsample.norm", 4 * width)
            affine(f"{prefix}.downsample.reduction", 2 * width, 4 * width, bias=False)
            width *= 2

    prefix = "decoder.model.decoder"
    width = dec.hidden_size
    affine(f"{prefix}.embed_tokens", dec.vocab_size, width, bias=False)
    affine(f"{prefix}.embed_positions", dec.max_positions + 2, width, bias=False)
    affine(f"{prefix}.layernorm_embedding", width)
    affine(f"{prefix}.layer_norm", width)
    affine("decoder.lm_head", dec.vocab_size, width, bias=False)
    for index in range(dec.num_layers):
        layer = f"{prefix}.layers.{index}"
        for attention in ("self_attn", "encoder_attn"):
            affine(f"{layer}.{attention}_layer_norm", width)
            for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                affine(f"{layer}.{attention}.{projection}", width, width)
        affine(f"{layer}.final_layer_norm", width)
        affine(f"{layer}.fc1", dec.intermediate_size, width)
        affine(f"{layer}.fc2", width, dec.intermediate_size)
    return shapes


def validate_header(checkpoint, expected: dict[str, tuple[int, ...]]) -> None:
    names = set(checkpoint.keys())
    if names != expected.keys():
        raise ValueError(
            "nougat weight names differ from its graph: "
            f"missing={sorted(expected.keys() - names)}, unexpected={sorted(names - expected.keys())}"
        )
    for name, shape in expected.items():
        view = checkpoint.get_slice(name)
        wanted_dtype = "I64" if name.endswith(".relative_position_index") else "F32"
        if view.get_dtype() != wanted_dtype or tuple(view.get_shape()) != shape:
            raise ValueError(f"nougat {name} must store {wanted_dtype} with shape {shape}")
