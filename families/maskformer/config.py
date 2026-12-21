# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The supported MaskFormer Swin-T COCO graph and its build-time image profile."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

NORM_EPS = 1e-5
PATCH_SIZE = 4
EMBED_DIM = 96
DEPTHS = (2, 2, 6, 2)
SWIN_HEADS = (3, 6, 12, 24)
WINDOW_SIZE = 7
HIDDEN_SIZE = 256
FPN_SIZE = 256
MASK_SIZE = 256
DECODER_LAYERS = 6
DECODER_HEADS = 8
FFN_SIZE = 2048
QUERIES = 100
NUM_LABELS = 133
SIZE_DIVISOR = 32
DEFAULT_SIZE = (800, 1344)
RESCALE = 1.0 / 255


def image_size(height: int | None, width: int | None) -> tuple[int, int]:
    if height is None and width is None:
        return DEFAULT_SIZE
    if any(
        type(size) is not int or not SIZE_DIVISOR <= size <= 1344 or size % SIZE_DIVISOR
        for size in (height, width)
    ):
        raise ValueError("image_height and image_width must both be multiples of 32 in [32, 1344]")
    return height, width


@dataclass(frozen=True)
class MaskFormerConfig:
    image_height: int
    image_width: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    labels: tuple[str, ...]

    @property
    def stage_resolutions(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (self.image_height // (PATCH_SIZE << stage), self.image_width // (PATCH_SIZE << stage))
            for stage in range(len(DEPTHS))
        )


def _unique_object(items: list[tuple[str, object]]) -> dict:
    values = {}
    for key, value in items:
        if key in values:
            raise ValueError(f"duplicate JSON key: {key}")
        values[key] = value
    return values


def _read(path: Path) -> dict:
    values = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(values, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return values


def _match(values: dict, expected: dict, name: str) -> None:
    if not isinstance(values, dict):
        raise ValueError(f"{name} must contain a JSON object")
    for key, value in expected.items():
        actual = values.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(
                f"MaskFormer Swin-T COCO requires {name}.{key}={value!r}, got {actual!r}"
            )


def _channels(processor: dict, name: str) -> tuple[float, float, float]:
    values = processor.get(name)
    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(type(value) not in (int, float) or not -1 <= value <= 1 for value in values)
    ):
        raise ValueError(f"{name} must contain three finite values in [-1, 1]")
    return tuple(float(value) for value in values)


def load(model_dir: Path, height: int | None, width: int | None) -> MaskFormerConfig:
    dimensions = image_size(height, width)
    model = _read(model_dir / "config.json")
    processor = _read(model_dir / "preprocessor_config.json")
    _match(
        model,
        {
            "model_type": "maskformer",
            "architectures": ["MaskFormerForInstanceSegmentation"],
            "fpn_feature_size": FPN_SIZE,
            "mask_feature_size": MASK_SIZE,
            "use_auxiliary_loss": False,
        },
        "config",
    )
    _match(
        model.get("backbone_config"),
        {
            "model_type": "swin",
            "num_channels": 3,
            "patch_size": PATCH_SIZE,
            "embed_dim": EMBED_DIM,
            "depths": list(DEPTHS),
            "num_heads": list(SWIN_HEADS),
            "window_size": WINDOW_SIZE,
            "mlp_ratio": 4.0,
            "hidden_act": "gelu",
            "qkv_bias": True,
            "use_absolute_embeddings": False,
            "layer_norm_eps": NORM_EPS,
        },
        "backbone_config",
    )
    _match(
        model.get("decoder_config"),
        {
            "model_type": "detr",
            "d_model": HIDDEN_SIZE,
            "decoder_layers": DECODER_LAYERS,
            "decoder_attention_heads": DECODER_HEADS,
            "decoder_ffn_dim": FFN_SIZE,
            "num_queries": QUERIES,
            "activation_function": "relu",
            "auxiliary_loss": False,
        },
        "decoder_config",
    )
    _match(processor, {"do_resize": True, "do_normalize": True}, "preprocessor_config")
    for key, expected in (("resample", 2), ("do_rescale", True), ("rescale_factor", RESCALE)):
        if processor.get(key, expected) != expected:
            raise ValueError(f"MaskFormer requires preprocessor_config.{key}={expected!r}")
    mean = _channels(processor, "image_mean")
    std = _channels(processor, "image_std")
    if any(value < 1e-6 for value in std):
        raise ValueError("image_std must be finite and at least 1e-6 per channel")
    raw_labels = model.get("id2label")
    if not isinstance(raw_labels, dict) or set(raw_labels) != {str(i) for i in range(NUM_LABELS)}:
        raise ValueError(f"id2label must map all {NUM_LABELS} contiguous COCO class IDs")
    labels = tuple(raw_labels[str(i)] for i in range(NUM_LABELS))
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("id2label requires nonempty class names")
    return MaskFormerConfig(*dimensions, mean, std, labels)
