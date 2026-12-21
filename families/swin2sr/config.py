# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint and image contract for the Swin2SR classical ×2 graph."""

import json
from dataclasses import dataclass
from pathlib import Path

WINDOW = 8
SCALE = 2
MIN_SIZE = 8
MAX_SIZE = 511
WIDTH = 180
HEADS = 6
DEPTHS = (6,) * 6


def padded_extent(size: int) -> int:
    if type(size) is not int or not MIN_SIZE <= size <= MAX_SIZE:
        raise ValueError(f"swin2sr image dimensions must be integers in [{MIN_SIZE}, {MAX_SIZE}]")
    return (size // WINDOW + 1) * WINDOW


@dataclass(frozen=True)
class Geometry:
    height: int
    width: int

    @property
    def padded(self) -> tuple[int, int]:
        return padded_extent(self.height), padded_extent(self.width)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"swin2sr duplicate configuration key {key!r}")
        result[key] = value
    return result


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f"swin2sr expects a configuration object in {path.name}")
    return value


def _matches(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(item, target) for item, target in zip(actual, expected, strict=True)
        )
    return actual == expected


def resolve(model_dir: Path, height: int | None, width: int | None) -> Geometry:
    model = _read_object(model_dir / "config.json")
    processor = _read_object(model_dir / "preprocessor_config.json")
    expected = {
        "model_type": "swin2sr",
        "architectures": ["Swin2SRForImageSuperResolution"],
        "image_size": 64,
        "patch_size": 1,
        "window_size": WINDOW,
        "embed_dim": WIDTH,
        "num_channels": 3,
        "num_channels_out": 3,
        "depths": list(DEPTHS),
        "num_heads": [HEADS] * len(DEPTHS),
        "num_layers": len(DEPTHS),
        "upsampler": "pixelshuffle",
        "upscale": SCALE,
        "img_range": 1.0,
        "qkv_bias": True,
        "use_absolute_embeddings": False,
        "resi_connection": "1conv",
        "mlp_ratio": 2.0,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
    }
    for key, value in expected.items():
        if not _matches(model.get(key, 3 if key == "num_channels_out" else None), value):
            raise ValueError(f"swin2sr classical ×2 requires config.json {key}={value!r}")
    if (
        processor.get("image_processor_type") != "Swin2SRImageProcessor"
        or processor.get("do_pad") is not True
        or processor.get("do_rescale") is not True
        or not _matches(processor.get("size_divisor", processor.get("pad_size")), WINDOW)
        or not _matches(processor.get("rescale_factor"), 1 / 255)
    ):
        raise ValueError("swin2sr requires symmetric window padding and RGB rescaling by 1/255")
    geometry = Geometry(64 if height is None else height, 64 if width is None else width)
    padded_extent(geometry.height)
    padded_extent(geometry.width)
    return geometry
