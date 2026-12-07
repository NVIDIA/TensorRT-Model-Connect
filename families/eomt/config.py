# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The EoMT checkpoint configuration this family builds, read and checked in one place.

Only the structure the graph and runtime reproduce is accepted: a square ViT encoder with GELU MLP
blocks, register tokens, query injection on the last `num_blocks` layers, transposed-convolution
upscaling blocks, and a pad-to-square bilinear image processor. Any unsupported setting is rejected
here rather than silently built into a different graph.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# PIL's bilinear filter, the processor's `resample` value.
_PIL_BILINEAR = 2
# Hardcoded epsilon of EomtLayerNorm2d in transformers.models.eomt.modeling_eomt.
LAYERNORM2D_EPS = 1e-6

_CLASS_INDEX = re.compile(r"0|[1-9][0-9]*")


@dataclass(frozen=True)
class EomtConfig:
    image_size: int
    patch_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    mlp_ratio: float
    layer_norm_eps: float
    num_queries: int
    num_register_tokens: int
    num_blocks: int
    num_upscale_blocks: int
    shortest_edge: int
    longest_edge: int
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    labels: tuple[str, ...]
    intermediate_size: int | None = None
    rope_theta: float | None = None

    @property
    def num_labels(self) -> int:
        return len(self.labels)

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def num_prefix_tokens(self) -> int:
        return 1 + self.num_register_tokens

    @property
    def mlp_hidden_size(self) -> int:
        if self.intermediate_size is not None:
            return self.intermediate_size
        return int(self.hidden_size * self.mlp_ratio)

    @property
    def mask_size(self) -> int:
        return self.grid_size * (2**self.num_upscale_blocks)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeats the key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"eomt checkpoint is missing {path.name}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except ValueError as error:
        raise ValueError(f"eomt {path.name} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"eomt {path.name} must be a JSON object")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NotImplementedError(f"eomt does not support this checkpoint: {message}")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _int_value(value, name: str) -> int:
    if not _is_int(value):
        raise ValueError(f"eomt {name} must be an integer, got {value!r}")
    return value


def _positive_int(value, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"eomt {name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(value, name: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"eomt {name} must be a non-negative integer, got {value!r}")
    return value


def _positive_float32(value, name: str) -> float:
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"eomt {name} must be a positive number, got {value!r}")
    with np.errstate(over="ignore", under="ignore"):
        stored = np.float32(value)
    if not (np.isfinite(stored) and stored > 0):
        raise ValueError(f"eomt {name} {value!r} does not fit a positive float32")
    return float(value)


def _channel_values(value, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"eomt {name} must hold three numbers")
    if not all(_is_finite_number(item) for item in value):
        raise ValueError(f"eomt {name} must hold three finite numbers, got {value!r}")
    return tuple(float(item) for item in value)


def _require_finite_normalization(
    rescale_factor: float, mean: tuple[float, float, float], std: tuple[float, float, float]
) -> None:
    """Validate fused normalization in float32 over every 8-bit pixel value, mirroring image_ops.cpp.

    The fast processor fuses rescale_factor into mean and std via factor = float32(1.0 / rescale_factor),
    then computes (float32(v) - float32(mean[c] * factor)) / float32(std[c] * factor).
    """

    limit = float(np.finfo(np.float32).max)
    for name, values in (("image_mean", mean), ("image_std", std)):
        if any(abs(value) > limit for value in values):
            raise ValueError(f"eomt {name} {list(values)!r} does not fit float32")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        inv_scale_f64 = 1.0 / rescale_factor
        if not math.isfinite(inv_scale_f64) or inv_scale_f64 <= 0.0 or inv_scale_f64 > limit:
            raise ValueError(f"eomt rescale_factor {rescale_factor!r} inverse does not fit float32")
        factor = np.float32(inv_scale_f64)
        if not (np.isfinite(factor) and factor > 0):
            raise ValueError(f"eomt rescale_factor {rescale_factor!r} inverse does not fit float32")
        pixels = np.arange(256, dtype=np.float32)
        for channel in range(3):
            fused_mean = np.float32(mean[channel]) * factor
            fused_std = np.float32(std[channel]) * factor
            if not (np.isfinite(fused_mean) and np.isfinite(fused_std) and fused_std != 0):
                raise ValueError(
                    f"eomt rescale_factor {rescale_factor!r}, image_mean {mean[channel]!r} and "
                    f"image_std {std[channel]!r} produce non-finite or zero fused parameters"
                )
            normalized = (pixels - fused_mean) / fused_std
            if not np.all(np.isfinite(normalized)):
                raise ValueError(
                    f"eomt rescale_factor {rescale_factor!r}, image_mean {mean[channel]!r} and "
                    f"image_std {std[channel]!r} do not normalize 8-bit values to finite float32"
                )


def _labels(config: dict) -> tuple[str, ...]:
    id2label = config.get("id2label")
    if not isinstance(id2label, dict) or not id2label:
        raise ValueError("eomt config.json must name its classes in id2label")
    if not all(isinstance(key, str) and _CLASS_INDEX.fullmatch(key) for key in id2label):
        raise ValueError(
            f"eomt id2label keys must be canonical class indices, got {sorted(map(str, id2label))!r}"
        )
    indexed = {int(key): value for key, value in id2label.items()}
    if sorted(indexed) != list(range(len(indexed))):
        raise ValueError("eomt id2label must cover the class indices 0..N-1")
    labels = tuple(indexed[index] for index in range(len(indexed)))
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("eomt id2label values must be non-empty strings")
    return labels


def load(model_dir: Path) -> EomtConfig:
    """Read and validate config.json and preprocessor_config.json of one EoMT checkpoint."""

    model_dir = Path(model_dir)
    config = _read_json(model_dir / "config.json")
    processor = _read_json(model_dir / "preprocessor_config.json")

    model_type = config.get("model_type")
    _require(model_type in ("eomt", "eomt_dinov3"), f"model_type {model_type!r}")
    dinov3 = model_type == "eomt_dinov3"
    architecture = (
        "EomtDinov3ForUniversalSegmentation" if dinov3 else "EomtForUniversalSegmentation"
    )
    architectures = config.get("architectures")
    _require(
        isinstance(architectures, list) and architecture in architectures,
        f"architectures {architectures!r}",
    )

    num_channels = _int_value(config.get("num_channels", 3), "num_channels")
    _require(num_channels == 3, f"num_channels {num_channels!r} (only RGB)")

    use_swiglu_ffn = config.get("use_swiglu_ffn", False)
    if not isinstance(use_swiglu_ffn, bool):
        raise ValueError(f"eomt use_swiglu_ffn must be a boolean, got {use_swiglu_ffn!r}")
    _require(not use_swiglu_ffn, "use_swiglu_ffn=True")

    hidden_act = config.get("hidden_act", "gelu")
    _require(hidden_act == "gelu", f"hidden_act {hidden_act!r}")

    image_size = _positive_int(config.get("image_size", 640), "image_size")
    patch_size = _positive_int(config.get("patch_size", 16), "patch_size")
    _require(
        image_size % patch_size == 0,
        f"image_size {image_size} is not divisible by patch_size {patch_size}",
    )
    hidden_size = _positive_int(config.get("hidden_size", 1024), "hidden_size")
    num_hidden_layers = _positive_int(config.get("num_hidden_layers", 24), "num_hidden_layers")
    num_attention_heads = _positive_int(
        config.get("num_attention_heads", 16), "num_attention_heads"
    )
    _require(
        hidden_size % num_attention_heads == 0,
        f"hidden_size {hidden_size} is not divisible by num_attention_heads {num_attention_heads}",
    )
    mlp_ratio = config.get("mlp_ratio", 4)
    if not _is_finite_number(mlp_ratio) or mlp_ratio <= 0:
        raise ValueError(f"eomt mlp_ratio must be a positive number, got {mlp_ratio!r}")
    mlp_width = float(mlp_ratio) * hidden_size
    _require(mlp_width == int(mlp_width) and int(mlp_width) > 0, f"mlp_ratio {mlp_ratio!r}")

    intermediate_size = None
    rope_theta = None
    if dinov3:
        intermediate_size = _positive_int(
            config.get("intermediate_size", 4 * hidden_size), "intermediate_size"
        )
        for name, expected in (
            ("query_bias", True),
            ("key_bias", False),
            ("value_bias", True),
            ("proj_bias", True),
            ("mlp_bias", True),
            ("use_gated_mlp", False),
        ):
            _require(config.get(name, expected) is expected, f"{name} must be {expected}")
        _require((hidden_size // num_attention_heads) % 4 == 0, "RoPE head width must divide by 4")
        rope = config.get("rope_parameters")
        if rope is None:
            rope = {}
        _require(isinstance(rope, dict), "rope_parameters must be an object")
        _require(rope.get("rope_type", "default") == "default", "rope_type must be default")
        _require(set(rope) <= {"rope_type", "rope_theta"}, "unsupported rope_parameters keys")
        rope_theta = _positive_float32(
            rope.get("rope_theta", config.get("rope_theta", 100.0)), "rope_theta"
        )
        _require(rope_theta >= 1.0, "rope_theta must be at least 1")

    layer_norm_eps = _positive_float32(config.get("layer_norm_eps", 1e-6), "layer_norm_eps")
    num_queries = _positive_int(config.get("num_queries", 200), "num_queries")
    num_register_tokens = _nonnegative_int(
        config.get("num_register_tokens", 4), "num_register_tokens"
    )
    num_blocks = _positive_int(config.get("num_blocks", 4), "num_blocks")
    _require(
        num_blocks <= num_hidden_layers,
        f"num_blocks {num_blocks} exceeds num_hidden_layers {num_hidden_layers}",
    )
    num_upscale_blocks = _nonnegative_int(config.get("num_upscale_blocks", 2), "num_upscale_blocks")
    # Guard against runaway upscaling dimensions overflowing int32 or memory.
    _require(
        num_upscale_blocks <= 6,
        f"num_upscale_blocks {num_upscale_blocks} exceeds supported maximum 6",
    )

    _require(processor.get("do_resize") is True, "a processor that does not resize")
    _require(processor.get("do_rescale") is True, "a processor that does not rescale")
    _require(processor.get("do_normalize") is True, "a processor that does not normalize")
    _require(processor.get("do_pad") is True, "a processor with do_pad != True")
    _require(
        processor.get("do_split_image", False) is False,
        "a processor with do_split_image=True",
    )
    _require(
        processor.get("do_center_crop") in (None, False),
        f"do_center_crop={processor.get('do_center_crop')!r}",
    )
    _require(processor.get("crop_size") is None, f"crop_size={processor.get('crop_size')!r}")
    _require(
        processor.get("default_to_square") in (None, False),
        f"default_to_square={processor.get('default_to_square')!r}",
    )
    data_format = processor.get("data_format")
    _require(
        data_format in (None, "channels_first"),
        f"data_format={data_format!r}",
    )
    resample = _int_value(processor.get("resample", _PIL_BILINEAR), "processor resample")
    _require(resample == _PIL_BILINEAR, f"resampling filter {resample!r} (only bilinear)")

    size = processor.get("size")
    _require(
        isinstance(size, dict) and set(size) == {"shortest_edge", "longest_edge"},
        f"processor size {size!r}; requires explicit shortest_edge and longest_edge",
    )
    shortest_edge = _positive_int(size["shortest_edge"], "processor shortest_edge")
    longest_edge = _positive_int(size["longest_edge"], "processor longest_edge")
    _require(
        shortest_edge == image_size and longest_edge == image_size,
        f"processor size {shortest_edge}x{longest_edge} does not match square image_size {image_size}",
    )

    rescale_factor = processor.get("rescale_factor")
    if not _is_finite_number(rescale_factor) or rescale_factor <= 0.0:
        raise ValueError(f"eomt rescale_factor must be a positive number, got {rescale_factor!r}")
    rescale_factor = float(rescale_factor)
    image_mean = _channel_values(processor.get("image_mean"), "image_mean")
    image_std = _channel_values(processor.get("image_std"), "image_std")
    if any(value == 0.0 for value in image_std):
        raise ValueError("eomt image_std must not contain zero")
    _require_finite_normalization(rescale_factor, image_mean, image_std)

    labels = _labels(config)
    return EomtConfig(
        image_size=image_size,
        patch_size=patch_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        mlp_ratio=float(mlp_ratio),
        layer_norm_eps=layer_norm_eps,
        num_queries=num_queries,
        num_register_tokens=num_register_tokens,
        num_blocks=num_blocks,
        num_upscale_blocks=num_upscale_blocks,
        shortest_edge=shortest_edge,
        longest_edge=longest_edge,
        rescale_factor=rescale_factor,
        image_mean=image_mean,
        image_std=image_std,
        labels=labels,
        intermediate_size=intermediate_size,
        rope_theta=rope_theta,
    )
