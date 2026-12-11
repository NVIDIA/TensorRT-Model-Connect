# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve architecture geometry and preprocessing for PoolFormer checkpoints."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from .support import matches_checkpoint


_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")
_INT32_MAX = 2**31 - 1
_DEFAULT_RESCALE_FACTOR = 1.0 / 255.0
_DEFAULT_GROUP_NORM_EPS = 1e-5


@dataclass(frozen=True)
class Config:
    image_size: int
    resize_shortest_edge: int
    num_channels: int
    num_encoder_blocks: int
    depths: tuple[int, ...]
    hidden_sizes: tuple[int, ...]
    patch_sizes: tuple[int, ...]
    strides: tuple[int, ...]
    paddings: tuple[int, ...]
    pool_size: int
    mlp_ratio: float
    use_layer_scale: bool
    group_norm_eps: float
    image_mean: list[float]
    image_std: list[float]
    labels: list[str]
    vocabulary_id: str

    def intermediate_size(self, stage: int) -> int:
        return int(self.hidden_sizes[stage] * self.mlp_ratio)


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or not 1 <= value <= _INT32_MAX:
        raise ValueError(f"PoolFormer requires a positive int32 {name}")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or not 0 <= value <= _INT32_MAX:
        raise ValueError(f"PoolFormer requires a non-negative int32 {name}")
    return value


def _int_tuple(
    value: object, name: str, count: int, *, allow_zero: bool = False
) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"PoolFormer {name} must be a list of length {count}")
    validator = _nonnegative_int if allow_zero else _positive_int
    return tuple(validator(item, f"{name}[{index}]") for index, item in enumerate(value))


def _float32(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"PoolFormer {name} requires a numeric value")
    try:
        (rounded,) = struct.unpack("=f", struct.pack("=f", value))
    except (OverflowError, struct.error) as error:
        raise ValueError(f"PoolFormer {name} must be finite in float32") from error
    if not math.isfinite(rounded):
        raise ValueError(f"PoolFormer {name} must be finite in float32")
    return rounded


def _finite_number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"PoolFormer {name} requires a numeric value")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"PoolFormer {name} must be finite") from error
    if not math.isfinite(number):
        raise ValueError(f"PoolFormer {name} must be finite")
    return number


def _runtime_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"PoolFormer {name} must be a string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"PoolFormer {name} must be valid UTF-8") from error
    return value


def _stats(processor: dict, key: str) -> list[float]:
    values = processor.get(key)
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"PoolFormer {key} requires three values")
    return [_float32(value, key) for value in values]


def _size_value(value: object, name: str, *, shortest_edge: bool = False) -> int:
    if isinstance(value, dict):
        if shortest_edge and value.keys() == {"shortest_edge"}:
            return _positive_int(value["shortest_edge"], name)
        if value.keys() != {"height", "width"}:
            raise ValueError(f"PoolFormer {name} has unsupported dimension keys")
        height = _positive_int(value["height"], f"{name}.height")
        width = _positive_int(value["width"], f"{name}.width")
        if height != width:
            raise ValueError(f"PoolFormer requires square {name}")
        return height
    return _positive_int(value, name)


def _scaled_dimension(value: float, name: str) -> int:
    if not 1 <= value < _INT32_MAX + 1:
        raise ValueError(f"PoolFormer {name} must fit a positive int32")
    return int(value)


def _preprocessing(processor: dict) -> tuple[int, int, list[float], list[float]]:
    if "do_resize_and_center_crop" in processor:
        if processor["do_resize_and_center_crop"] is not True:
            raise ValueError("PoolFormer preprocessing requires resize and center crop")
    for flag, operation in (
        ("do_resize", "resize"),
        ("do_center_crop", "center crop"),
        ("do_rescale", "rescale"),
        ("do_normalize", "normalize"),
    ):
        if processor.get(flag, True) is not True:
            raise ValueError(f"PoolFormer preprocessing requires {operation}")
    if _positive_int(processor.get("resample", 3), "resample") != 3:
        raise ValueError("PoolFormer preprocessing requires bicubic resize (resample=3)")
    rescale = _finite_number(
        processor.get("rescale_factor", _DEFAULT_RESCALE_FACTOR), "rescale_factor"
    )
    if not math.isclose(rescale, _DEFAULT_RESCALE_FACTOR, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError("PoolFormer preprocessing requires rescale_factor 1/255")

    raw_size = processor.get("size", 224)
    size = _size_value(raw_size, "size", shortest_edge=True)
    crop_size = (
        _size_value(processor["crop_size"], "crop_size") if "crop_size" in processor else 224
    )
    if crop_size != size:
        raise ValueError("PoolFormer crop_size must equal size")

    crop_pct_raw = processor.get("crop_pct", 0.9)
    if crop_pct_raw is None:
        if isinstance(raw_size, dict) and "shortest_edge" not in raw_size:
            raise ValueError("PoolFormer requires shortest_edge size when crop_pct is null")
        resize_shortest_edge = size
    else:
        crop_pct = _finite_number(crop_pct_raw, "crop_pct")
        if not 0.0 < crop_pct <= 1.0:
            raise ValueError("PoolFormer crop_pct must lie in (0, 1]")
        resize_shortest_edge = _scaled_dimension(size / crop_pct, "resize shortest edge")
    if resize_shortest_edge < crop_size:
        raise ValueError("PoolFormer resize shortest edge must cover the center crop")

    mean = _stats(processor, "image_mean")
    std = _stats(processor, "image_std")
    for offset, deviation in zip(mean, std, strict=True):
        if deviation <= 0.0:
            raise ValueError("PoolFormer image_std values must be positive in float32")
        max_residual = max(abs(offset), abs(1.0 - offset))
        if max_residual / deviation > _FLOAT32_MAX:
            raise ValueError("PoolFormer image_mean and image_std would overflow normalized pixels")
    return crop_size, resize_shortest_edge, mean, std


def _labels(metadata: dict) -> list[str]:
    mapping = metadata.get("id2label")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("PoolFormer requires an id2label vocabulary")
    labels = [mapping.get(str(index)) for index in range(len(mapping))]
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("PoolFormer requires consecutive class indices with nonempty labels")
    if _positive_int(metadata.get("num_labels", len(labels)), "num_labels") != len(labels):
        raise ValueError("PoolFormer num_labels disagrees with id2label")
    return [_runtime_text(label, f"id2label[{index}]") for index, label in enumerate(labels)]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"PoolFormer checkpoint contains duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ValueError(f"PoolFormer {path.name} contains raw NUL bytes")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"PoolFormer {path.name} must contain a JSON object")
    return value


def _validate_spatial_geometry(
    image_size: int,
    patch_sizes: tuple[int, ...],
    strides: tuple[int, ...],
    paddings: tuple[int, ...],
) -> None:
    spatial = image_size
    for stage, (kernel, stride, pad) in enumerate(zip(patch_sizes, strides, paddings, strict=True)):
        numerator = spatial + 2 * pad - kernel
        if numerator < 0:
            raise ValueError(f"PoolFormer stage {stage} patch embedding collapses spatial size")
        spatial = numerator // stride + 1
        if spatial < 1:
            raise ValueError(f"PoolFormer stage {stage} spatial output must be positive")


def resolve(model_dir: Path) -> Config:
    metadata = _read_json(model_dir / "config.json")
    processor = _read_json(model_dir / "preprocessor_config.json")
    if not matches_checkpoint(metadata):
        raise ValueError("PoolFormer requires a PoolFormerForImageClassification checkpoint")
    if metadata.get("hidden_act", "gelu") != "gelu":
        raise ValueError("PoolFormer requires exact GELU activation")
    num_channels = _positive_int(metadata.get("num_channels", 3), "num_channels")
    if num_channels != 3:
        raise ValueError("PoolFormer requires 3-channel RGB inputs")

    num_blocks = _positive_int(metadata.get("num_encoder_blocks", 4), "num_encoder_blocks")
    depths = _int_tuple(metadata.get("depths"), "depths", num_blocks)
    hidden_sizes = _int_tuple(metadata.get("hidden_sizes"), "hidden_sizes", num_blocks)
    patch_sizes = _int_tuple(metadata.get("patch_sizes"), "patch_sizes", num_blocks)
    strides = _int_tuple(metadata.get("strides"), "strides", num_blocks)
    paddings = _int_tuple(metadata.get("padding"), "padding", num_blocks, allow_zero=True)
    if _positive_int(metadata.get("num_hidden_layers", sum(depths)), "num_hidden_layers") != sum(
        depths
    ):
        raise ValueError("PoolFormer num_hidden_layers must equal sum(depths)")

    pool_size = _positive_int(metadata.get("pool_size", 3), "pool_size")
    if pool_size % 2 != 1:
        raise ValueError("PoolFormer requires an odd pool_size for same-padding AvgPool2d")

    mlp_ratio = _finite_number(metadata.get("mlp_ratio", 4.0), "mlp_ratio")
    if mlp_ratio <= 0.0:
        raise ValueError("PoolFormer mlp_ratio must be positive")
    for stage, width in enumerate(hidden_sizes):
        _scaled_dimension(width * mlp_ratio, f"stage {stage} intermediate_size")

    use_layer_scale = metadata.get("use_layer_scale", True)
    if not isinstance(use_layer_scale, bool):
        raise ValueError("PoolFormer use_layer_scale must be a boolean")

    image_size, resize_shortest_edge, mean, std = _preprocessing(processor)
    _validate_spatial_geometry(image_size, patch_sizes, strides, paddings)

    vocabulary_id = _runtime_text(metadata.get("vocabulary_id", ""), "vocabulary_id")

    return Config(
        image_size=image_size,
        resize_shortest_edge=resize_shortest_edge,
        num_channels=num_channels,
        num_encoder_blocks=num_blocks,
        depths=depths,
        hidden_sizes=hidden_sizes,
        patch_sizes=patch_sizes,
        strides=strides,
        paddings=paddings,
        pool_size=pool_size,
        mlp_ratio=mlp_ratio,
        use_layer_scale=use_layer_scale,
        group_norm_eps=_DEFAULT_GROUP_NORM_EPS,
        image_mean=mean,
        image_std=std,
        labels=_labels(metadata),
        vocabulary_id=vocabulary_id,
    )
