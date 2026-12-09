# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the topology's exact FP32 tensors from the checkpoint safetensors."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import Config

EMBED = "prophetnet.word_embeddings.weight"


def load_weights(directory: Path, cfg: Config) -> dict[str, np.ndarray]:
    width = cfg.width
    shapes: dict[str, tuple[int, ...]] = {EMBED: (cfg.vocab, width)}

    def affine(name: str, out: int, source: int | None = None) -> None:
        shapes[f"{name}.weight"] = (out,) if source is None else (out, source)
        shapes[f"{name}.bias"] = (out,)

    for tower, count, expanded in (
        ("encoder", cfg.encoder_layers, cfg.encoder_ffn),
        ("decoder", cfg.decoder_layers, cfg.decoder_ffn),
    ):
        prefix = f"prophetnet.{tower}"
        shapes[f"{prefix}.position_embeddings.weight"] = (cfg.positions, width)
        affine(f"{prefix}.embeddings_layer_norm", width)
        for index in range(count):
            layer = f"{prefix}.layers.{index}"
            for attention in ("self_attn",) if tower == "encoder" else ("self_attn", "cross_attn"):
                for projection in ("query", "key", "value", "out"):
                    affine(f"{layer}.{attention}.{projection}_proj", width, width)
                affine(f"{layer}.{attention}_layer_norm", width)
            affine(f"{layer}.feed_forward.intermediate", expanded, width)
            affine(f"{layer}.feed_forward.output", width, expanded)
            affine(f"{layer}.feed_forward_layer_norm", width)
            if tower == "decoder":
                affine(
                    f"{layer}.self_attn.relative_pos_embeddings",
                    cfg.decoder_heads * cfg.buckets,
                    width,
                )

    shapes["prophetnet.decoder.ngram_embeddings.weight"] = (cfg.ngram, width)
    path = directory / "model.safetensors"
    with safe_open(path, framework="np") as checkpoint:
        keys = set(checkpoint.keys())
        for key, shape in shapes.items():
            if key not in keys:
                raise ValueError(f"Missing ProphetNet weight {key}")
            entry = checkpoint.get_slice(key)
            if tuple(entry.get_shape()) != shape or entry.get_dtype() != "F32":
                raise ValueError(f"ProphetNet weight {key} must be FP32 with shape {shape}")
        return {key: checkpoint.get_tensor(key) for key in shapes}
