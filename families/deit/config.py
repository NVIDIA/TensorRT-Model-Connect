# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the geometry and preprocessing of a distilled DeiT checkpoint."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path


_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


@dataclass(frozen=True)
class Config:
    image_size: int
    resize_size: int
    patch_size: int
    width: int
    layers: int
    heads: int
    intermediate_size: int
    epsilon: float
    image_mean: list[float]
    image_std: list[float]
    labels: list[str]
    vocabulary_id: str

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"DeiT requires a positive integer {name}")
    return value


def _square_size(value, name: str) -> int:
    if isinstance(value, dict):
        if value.get("height") != value.get("width"):
            raise ValueError(f"DeiT requires square {name}")
        value = value.get("height")
    return _positive_int(value, name)


def _float32(value, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"DeiT {name} requires a numeric value")
    try:
        (rounded,) = struct.unpack("=f", struct.pack("=f", value))
    except (OverflowError, struct.error) as error:
        raise ValueError(f"DeiT {name} must be finite in float32") from error
    if not math.isfinite(rounded):
        raise ValueError(f"DeiT {name} must be finite in float32")
    return rounded


def _stats(processor: dict, key: str) -> list[float]:
    values = processor[key]
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"DeiT {key} requires three values")
    return [_float32(value, key) for value in values]


def _preprocessing(processor: dict, image_size: int) -> tuple[int, list[float], list[float]]:
    for flag, operation in (
        ("do_resize", "resize"),
        ("do_center_crop", "center crop"),
        ("do_rescale", "rescale"),
        ("do_normalize", "normalize"),
    ):
        if processor.get(flag, True) is not True:
            raise ValueError(f"DeiT preprocessing requires {operation}")
    if processor.get("resample", 3) != 3:
        raise ValueError("DeiT preprocessing requires bicubic resize")
    if processor.get("rescale_factor", 1 / 255) != 1 / 255:
        raise ValueError("DeiT preprocessing requires rescale_factor 1/255")
    if _square_size(processor["crop_size"], "crop size") != image_size:
        raise ValueError("DeiT crop size must equal the checkpoint image size")
    resize = _square_size(processor["size"], "resize size")
    if resize < image_size:
        raise ValueError("DeiT resize size must cover the center crop")
    mean = _stats(processor, "image_mean")
    std = _stats(processor, "image_std")
    for offset, deviation in zip(mean, std, strict=True):
        if deviation <= 0:
            raise ValueError("DeiT image_std values must be positive in float32")
        max_residual = max(abs(offset), abs(1.0 - offset))
        if max_residual / deviation > _FLOAT32_MAX:
            raise ValueError("DeiT image_mean and image_std would overflow normalized pixels")
    return resize, mean, std


def _labels(metadata: dict) -> list[str]:
    mapping = metadata.get("id2label")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("DeiT requires an id2label vocabulary")
    labels = [mapping.get(str(index)) for index in range(len(mapping))]
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("DeiT requires consecutive class indices with nonempty labels")
    if metadata.get("num_labels", len(labels)) != len(labels):
        raise ValueError("DeiT num_labels disagrees with id2label")
    return labels


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"DeiT checkpoint contains duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"DeiT {path.name} must contain a JSON object")
    return value


def resolve(model_dir: Path) -> Config:
    metadata = _read_json(model_dir / "config.json")
    processor = _read_json(model_dir / "preprocessor_config.json")
    if metadata.get("model_type") != "deit" or metadata.get("architectures") != [
        "DeiTForImageClassificationWithTeacher"
    ]:
        raise ValueError("DeiT requires a DeiTForImageClassificationWithTeacher checkpoint")
    if metadata.get("hidden_act", "gelu") != "gelu" or metadata.get("qkv_bias", True) is not True:
        raise ValueError("DeiT requires exact GELU and biased QKV projections")
    if metadata.get("num_channels", 3) != 3:
        raise ValueError("DeiT requires RGB patch embeddings")

    image_size = _square_size(metadata["image_size"], "image size")
    patch_size = _square_size(metadata["patch_size"], "patch size")
    width = _positive_int(metadata["hidden_size"], "hidden size")
    heads = _positive_int(metadata["num_attention_heads"], "head count")
    if image_size % patch_size or width % heads:
        raise ValueError("DeiT image size and hidden size must divide into patches and heads")
    epsilon = _float32(metadata.get("layer_norm_eps", 1e-12), "layer_norm_eps")
    if epsilon <= 0:
        raise ValueError("DeiT layer_norm_eps must be positive in float32")
    resize, mean, std = _preprocessing(processor, image_size)
    vocabulary_id = metadata.get("vocabulary_id", "")
    if not isinstance(vocabulary_id, str):
        raise ValueError("DeiT vocabulary_id must be a string")
    return Config(
        image_size=image_size,
        resize_size=resize,
        patch_size=patch_size,
        width=width,
        layers=_positive_int(metadata["num_hidden_layers"], "layer count"),
        heads=heads,
        intermediate_size=_positive_int(metadata["intermediate_size"], "intermediate size"),
        epsilon=epsilon,
        image_mean=mean,
        image_std=std,
        labels=_labels(metadata),
        vocabulary_id=vocabulary_id,
    )
