# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve OWL-ViT tower geometry from its config and exact checkpoint shapes."""

from __future__ import annotations

import json
import math
import struct
import re
from pathlib import Path

# Defaults of OwlViTVisionConfig / OwlViTTextConfig, used only where config.json
# is silent. A head count cannot be read off a tensor shape.
_DEFAULT_HEADS = {"vision": 12, "text": 8}
_DEFAULT_EPS = 1e-5

_FALLBACK_IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
_FALLBACK_IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def _require(shapes, key):
    if key not in shapes:
        raise KeyError(f"owlvit checkpoint is missing '{key}'")
    return shapes[key]


def _count_layers(shapes, prefix):
    pattern = re.compile(re.escape(prefix) + r"\.encoder\.layers\.(\d+)\.")
    indices = {int(match.group(1)) for key in shapes if (match := pattern.match(key))}
    if not indices or sorted(indices) != list(range(len(indices))):
        raise ValueError(f"owlvit {prefix} encoder layers are not a contiguous range")
    return len(indices)


def _tower(shapes, stated, prefix, which):
    hidden = _require(shapes, f"{prefix}.encoder.layers.0.layer_norm1.weight")[0]
    heads = stated.get("num_attention_heads", _DEFAULT_HEADS[which])
    if type(heads) is not int or heads <= 0:
        raise ValueError(f"owlvit {which} attention head count must be a positive integer")
    if hidden % heads:
        raise ValueError(f"owlvit {which} width {hidden} is not divisible by {heads} heads")
    activation = stated.get("hidden_act", "quick_gelu")
    if activation != "quick_gelu":
        raise NotImplementedError(f"owlvit {which} uses unsupported activation: {activation}")
    return {
        "hidden_size": int(hidden),
        "num_heads": heads,
        "head_dim": int(hidden) // heads,
        "intermediate_size": int(_require(shapes, f"{prefix}.encoder.layers.0.mlp.fc1.weight")[0]),
        "num_layers": _count_layers(shapes, prefix),
        "eps": float(stated.get("layer_norm_eps", _DEFAULT_EPS)),
    }


def _validate_image_statistics(means, deviations):
    if len(means) != 3 or len(deviations) != 3:
        raise ValueError("owlvit image statistics must have three channels")
    for index, value in enumerate([*means, *deviations]):
        try:
            stored = struct.unpack("f", struct.pack("f", value))[0]
        except OverflowError as error:
            raise ValueError("owlvit image statistics must be finite FP32") from error
        if not math.isfinite(stored) or (index >= 3 and stored <= 0):
            raise ValueError("owlvit means must be finite and standard deviations positive in FP32")


def resolve(model_dir: Path, shapes: dict) -> dict:
    """Return the geometry the builders and the runtime need.

    ``shapes`` maps every checkpoint tensor name to its shape.
    """
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())

    text = _tower(shapes, config.get("text_config", {}), "owlvit.text_model", "text")
    vision = _tower(shapes, config.get("vision_config", {}), "owlvit.vision_model", "vision")

    text["vocab_size"] = int(
        _require(shapes, "owlvit.text_model.embeddings.token_embedding.weight")[0]
    )
    # The text position table is the prompt length: this checkpoint trains on 16
    # tokens per query, not CLIP's 77.
    text["max_position_embeddings"] = int(
        _require(shapes, "owlvit.text_model.embeddings.position_embedding.weight")[0]
    )

    patch = _require(shapes, "owlvit.vision_model.embeddings.patch_embedding.weight")
    vision["patch_size"] = int(patch[-1])
    positions = int(_require(shapes, "owlvit.vision_model.embeddings.position_embedding.weight")[0])
    # One class token precedes a square patch grid.
    grid = round((positions - 1) ** 0.5)
    if grid * grid + 1 != positions:
        raise ValueError(f"owlvit position table of {positions} rows is not a square grid plus one")
    vision["num_patches"] = grid * grid
    vision["grid"] = grid
    vision["num_positions"] = positions
    vision["image_size"] = grid * vision["patch_size"]
    stated_size = config.get("vision_config", {}).get("image_size")
    if stated_size is not None and int(stated_size) != vision["image_size"]:
        raise ValueError(
            f"owlvit config.json states image_size {stated_size} but the position table "
            f"describes {vision['image_size']}"
        )

    preprocessor = model_dir / "preprocessor_config.json"
    image_mean, image_std = _FALLBACK_IMAGE_MEAN, _FALLBACK_IMAGE_STD
    if preprocessor.is_file():
        loaded = json.loads(preprocessor.read_text())
        image_mean = [float(v) for v in loaded.get("image_mean", image_mean)]
        image_std = [float(v) for v in loaded.get("image_std", image_std)]
    _validate_image_statistics(image_mean, image_std)

    return {
        "text": text,
        "vision": vision,
        "query_dim": int(_require(shapes, "class_head.dense0.weight")[0]),
        "image_mean": image_mean,
        "image_std": image_std,
    }
