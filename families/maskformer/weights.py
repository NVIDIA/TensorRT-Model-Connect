# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the inference tensors in the MaskFormer Swin-T safetensors file."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import (
    DECODER_LAYERS,
    DEPTHS,
    EMBED_DIM,
    FFN_SIZE,
    FPN_SIZE,
    HIDDEN_SIZE,
    MASK_SIZE,
    NUM_LABELS,
    PATCH_SIZE,
    QUERIES,
    SWIN_HEADS,
    WINDOW_SIZE,
)

_ENCODER = "model.pixel_level_module.encoder"
_PIXEL = "model.pixel_level_module.decoder"
_TRANSFORMER = "model.transformer_module"


def expected_tensors() -> dict[str, tuple[tuple[int, ...], str]]:
    tensors = {}

    def add(name, shape, dtype="F32"):
        tensors[name] = (shape, dtype)

    def affine(prefix, shape, *, bias=True):
        add(f"{prefix}.weight", shape)
        if bias:
            add(f"{prefix}.bias", (shape[0],))

    affine(
        f"{_ENCODER}.model.embeddings.patch_embeddings.projection",
        (EMBED_DIM, 3, PATCH_SIZE, PATCH_SIZE),
    )
    affine(f"{_ENCODER}.model.embeddings.norm", (EMBED_DIM,))
    for stage, (depth, heads) in enumerate(zip(DEPTHS, SWIN_HEADS, strict=True)):
        dim = EMBED_DIM << stage
        prefix = f"{_ENCODER}.model.encoder.layers.{stage}"
        affine(f"{_ENCODER}.hidden_states_norms.{stage}", (dim,))
        for block in range(depth):
            name = f"{prefix}.blocks.{block}"
            for norm in ("before", "after"):
                affine(f"{name}.layernorm_{norm}", (dim,))
            attention = f"{name}.attention.self"
            for projection in ("query", "key", "value"):
                affine(f"{attention}.{projection}", (dim, dim))
            add(f"{attention}.relative_position_bias_table", ((2 * WINDOW_SIZE - 1) ** 2, heads))
            add(f"{attention}.relative_position_index", (WINDOW_SIZE**2, WINDOW_SIZE**2), "I64")
            affine(f"{name}.attention.output.dense", (dim, dim))
            affine(f"{name}.intermediate.dense", (4 * dim, dim))
            affine(f"{name}.output.dense", (dim, 4 * dim))
        if stage < len(DEPTHS) - 1:
            affine(f"{prefix}.downsample.norm", (4 * dim,))
            affine(f"{prefix}.downsample.reduction", (2 * dim, 4 * dim), bias=False)
    channels = EMBED_DIM << (len(DEPTHS) - 1)
    affine(f"{_PIXEL}.fpn.stem.0", (FPN_SIZE, channels, 3, 3), bias=False)
    affine(f"{_PIXEL}.fpn.stem.1", (FPN_SIZE,))
    for stage in range(len(DEPTHS) - 1):
        prefix = f"{_PIXEL}.fpn.layers.{stage}"
        width = channels >> (stage + 1)
        affine(f"{prefix}.proj.0", (FPN_SIZE, width, 1, 1), bias=False)
        affine(f"{prefix}.proj.1", (FPN_SIZE,))
        affine(f"{prefix}.block.0", (FPN_SIZE, FPN_SIZE, 3, 3), bias=False)
        affine(f"{prefix}.block.1", (FPN_SIZE,))
    affine(f"{_PIXEL}.mask_projection", (MASK_SIZE, FPN_SIZE, 3, 3))

    affine(f"{_TRANSFORMER}.input_projection", (HIDDEN_SIZE, channels, 1, 1))
    add(f"{_TRANSFORMER}.queries_embedder.weight", (QUERIES, HIDDEN_SIZE))
    for layer in range(DECODER_LAYERS):
        prefix = f"{_TRANSFORMER}.decoder.layers.{layer}"
        for attention in ("self_attn", "encoder_attn"):
            for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                affine(f"{prefix}.{attention}.{projection}", (HIDDEN_SIZE, HIDDEN_SIZE))
            affine(f"{prefix}.{attention}_layer_norm", (HIDDEN_SIZE,))
        affine(f"{prefix}.fc1", (FFN_SIZE, HIDDEN_SIZE))
        affine(f"{prefix}.fc2", (HIDDEN_SIZE, FFN_SIZE))
        affine(f"{prefix}.final_layer_norm", (HIDDEN_SIZE,))
    affine(f"{_TRANSFORMER}.decoder.layernorm", (HIDDEN_SIZE,))
    affine("class_predictor", (NUM_LABELS + 1, HIDDEN_SIZE))
    for layer in range(3):
        affine(f"mask_embedder.{layer}.0", (MASK_SIZE if layer == 2 else HIDDEN_SIZE, HIDDEN_SIZE))
    return tensors


def load(model_dir: Path) -> dict[str, np.ndarray]:
    expected = expected_tensors()
    # The backbone's pooling output and training criterion are outside the inference path.
    unused = {
        f"{_ENCODER}.model.layernorm.weight",
        f"{_ENCODER}.model.layernorm.bias",
        "criterion.empty_weight",
    }
    weights = {}
    with safe_open(model_dir / "model.safetensors", framework="np") as checkpoint:
        names = set(checkpoint.keys())
        missing = sorted(expected.keys() - names)
        unexpected = sorted(names - expected.keys() - unused)
        if missing or unexpected:
            raise ValueError(
                f"MaskFormer tensor mismatch. Missing: {missing}. Unexpected: {unexpected}"
            )
        for name, (shape, dtype) in expected.items():
            tensor = checkpoint.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
                raise ValueError(
                    f"MaskFormer tensor {name} must have shape {shape} and dtype {dtype}"
                )
            array = checkpoint.get_tensor(name)
            if dtype == "F32" and not np.isfinite(array).all():
                raise ValueError(f"MaskFormer tensor {name} contains nonfinite values")
            weights[name] = array
    return weights
