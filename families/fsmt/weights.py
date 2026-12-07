# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map native F32 FSMT safetensors with a shared vocabulary matrix."""

import numpy as np
from safetensors import safe_open

from .config import Config


EMBEDDING = "model.encoder.embed_tokens.weight"
TIED_ALIASES = ("model.decoder.embed_tokens.weight", "model.decoder.output_projection.weight")


def weight_shapes(config: Config):
    width = config.width
    positions = (config.positions + 2, width)
    shapes = {
        EMBEDDING: (config.source_vocab, width),
        "model.encoder.embed_positions.weight": positions,
        "model.decoder.embed_positions.weight": positions,
    }
    for tower, layers, ffn, attention in (
        ("encoder", config.encoder_layers, config.encoder_ffn, ("self_attn",)),
        ("decoder", config.decoder_layers, config.decoder_ffn, ("self_attn", "encoder_attn")),
    ):
        for index in range(layers):
            layer = f"model.{tower}.layers.{index}"
            for name in attention:
                for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    shapes[f"{layer}.{name}.{projection}.weight"] = (width, width)
                    shapes[f"{layer}.{name}.{projection}.bias"] = (width,)
            for name in (*attention, "final"):
                for field in ("weight", "bias"):
                    shapes[f"{layer}.{name}_layer_norm.{field}"] = (width,)
            shapes[f"{layer}.fc1.weight"] = (ffn, width)
            shapes[f"{layer}.fc1.bias"] = (ffn,)
            shapes[f"{layer}.fc2.weight"] = (width, ffn)
            shapes[f"{layer}.fc2.bias"] = (width,)
    return shapes


def load_weights(directory, config: Config):
    shapes = weight_shapes(config)
    with safe_open(directory / "model.safetensors", framework="numpy") as checkpoint:
        names = set(checkpoint.keys())
        embeddings = tuple(key for key in (EMBEDDING, *TIED_ALIASES) if key in names)
        if not embeddings:
            raise ValueError(f"FSMT checkpoint is missing {EMBEDDING}")
        for key in embeddings:
            shapes[key] = shapes[EMBEDDING]
        if EMBEDDING not in names:
            del shapes[EMBEDDING]
        missing = shapes.keys() - names
        unexpected = names - shapes.keys()
        if missing or unexpected:
            raise ValueError(
                f"Unexpected FSMT tensor set: missing {sorted(missing)}, extra {sorted(unexpected)}"
            )
        for key, shape in shapes.items():
            tensor = checkpoint.get_slice(key)
            if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != shape:
                raise ValueError(f"FSMT {key} must be F32 with shape {shape}")
        tensors = {}
        for key in shapes:
            tensor = checkpoint.get_tensor(key)
            if not np.isfinite(tensor).all():
                raise ValueError(f"FSMT {key} contains non-finite weights")
            tensors[key] = tensor
    embedding = tensors[embeddings[0]]
    for key in embeddings[1:]:
        if not np.array_equal(embedding, tensors[key]):
            raise ValueError(f"FSMT {key} differs from the tied embedding")
    for key in TIED_ALIASES:
        tensors.pop(key, None)
    tensors[EMBEDDING] = embedding
    return tensors
