# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate I-JEPA configuration, image processor metadata, and safetensors weights."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

RESAMPLE_BILINEAR = 2
EXPECTED_RESCALE_FACTOR = 1.0 / 255.0
MAX_IMAGE_SIDE = 4096
MAX_HIDDEN_SIZE = 16384
MAX_INTERMEDIATE_SIZE = 65536
MAX_LAYERS = 256


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _read_object(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required configuration file is missing: {path}")
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _require_int(raw: dict, key: str, *, minimum: int = 1, maximum: int | None = None) -> int:
    if key not in raw:
        raise ValueError(f"Missing I-JEPA config field: {key}")
    value = raw[key]
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid I-JEPA {key}: {value!r}")
    return value


def _require_bool(raw: dict, key: str, *, expected: bool | None = None, default: bool | None = None) -> bool:
    if key not in raw:
        if default is not None:
            return default
        raise ValueError(f"Missing I-JEPA config field: {key}")
    value = raw[key]
    if type(value) is not bool:
        raise ValueError(f"Invalid I-JEPA {key}: {value!r}")
    if expected is not None and value is not expected:
        raise ValueError(f"Unsupported I-JEPA {key}: {value!r}")
    return value


def _require_number(raw: dict, key: str, *, minimum: float, maximum: float, default: float | None = None) -> float:
    if key not in raw:
        if default is not None:
            return default
        raise ValueError(f"Missing I-JEPA config field: {key}")
    value = raw[key]
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"Invalid I-JEPA {key}: {value!r}")
    return float(value)


def _require_pair_int(raw: dict, key: str, *, minimum: int = 1, maximum: int = MAX_IMAGE_SIDE) -> tuple[int, int]:
    if key not in raw:
        raise ValueError(f"Missing I-JEPA config field: {key}")
    value = raw[key]
    if type(value) is int:
        if not minimum <= value <= maximum:
            raise ValueError(f"Invalid I-JEPA {key}: {value!r}")
        return (value, value)
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(type(item) is int and minimum <= item <= maximum for item in value)
    ):
        return (value[0], value[1])
    raise ValueError(f"Invalid I-JEPA {key}: {value!r}")


def _require_triple(raw: dict, key: str, *, minimum: float, maximum: float) -> list[float]:
    if key not in raw:
        raise ValueError(f"Missing I-JEPA processor field: {key}")
    value = raw[key]
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(
            type(item) not in (int, float) or not math.isfinite(item) or not minimum <= item <= maximum
            for item in value
        )
    ):
        raise ValueError(f"Invalid I-JEPA {key}: {value!r}")
    return [float(item) for item in value]


def read_metadata(model_dir: Path) -> dict:
    model_dir = Path(model_dir)
    config = _read_object(model_dir / "config.json")

    if config.get("model_type") != "ijepa":
        raise ValueError(f"Unsupported I-JEPA model_type: {config.get('model_type')!r}")

    if "architectures" in config:
        architectures = config["architectures"]
        if (
            not isinstance(architectures, list)
            or not architectures
            or any(type(arch) is not str or arch != "IJepaModel" for arch in architectures)
        ):
            raise ValueError(f"Unsupported I-JEPA architectures: {architectures!r}")

    if "add_pooling_layer" in config:
        _require_bool(config, "add_pooling_layer", expected=False)
    if "use_mask_token" in config:
        _require_bool(config, "use_mask_token", expected=False)

    num_channels = _require_int(config, "num_channels", minimum=3, maximum=3)
    hidden_size = _require_int(config, "hidden_size", minimum=1, maximum=MAX_HIDDEN_SIZE)
    intermediate_size = _require_int(config, "intermediate_size", minimum=1, maximum=MAX_INTERMEDIATE_SIZE)
    num_hidden_layers = _require_int(config, "num_hidden_layers", minimum=1, maximum=MAX_LAYERS)
    num_attention_heads = _require_int(config, "num_attention_heads", minimum=1, maximum=hidden_size)
    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            f"I-JEPA hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        )

    if "mlp_ratio" in config:
        mlp_ratio = _require_number(config, "mlp_ratio", minimum=1e-6, maximum=64.0)
        if abs(hidden_size * mlp_ratio - intermediate_size) > 1e-6:
            raise ValueError(
                f"I-JEPA mlp_ratio ({mlp_ratio}) disagrees with intermediate_size ({intermediate_size})"
            )

    if config.get("hidden_act") != "gelu":
        raise ValueError(f"Unsupported I-JEPA hidden_act: {config.get('hidden_act')!r}")

    qkv_bias = _require_bool(config, "qkv_bias", default=True)
    layer_norm_eps = _require_number(config, "layer_norm_eps", minimum=1e-12, maximum=1.0, default=1e-12)
    if not np.isfinite(np.float32(layer_norm_eps)) or np.float32(layer_norm_eps) <= np.float32(0.0):
        raise ValueError(f"I-JEPA layer_norm_eps underflows float32: {layer_norm_eps!r}")

    image_h, image_w = _require_pair_int(config, "image_size", minimum=1, maximum=MAX_IMAGE_SIDE)
    patch_h, patch_w = _require_pair_int(config, "patch_size", minimum=1, maximum=MAX_IMAGE_SIDE)
    if image_h % patch_h != 0 or image_w % patch_w != 0:
        raise ValueError(
            f"I-JEPA image_size ({image_h}, {image_w}) must be divisible by patch_size ({patch_h}, {patch_w})"
        )
    grid_rows = image_h // patch_h
    grid_cols = image_w // patch_w

    processor = _read_object(model_dir / "preprocessor_config.json")
    if processor.get("image_processor_type") != "ViTImageProcessor":
        raise ValueError(
            f"Unsupported I-JEPA image_processor_type: {processor.get('image_processor_type')!r}"
        )
    _require_bool(processor, "do_resize", expected=True)
    _require_bool(processor, "do_rescale", expected=True)
    _require_bool(processor, "do_normalize", expected=True)
    if "do_center_crop" in processor:
        _require_bool(processor, "do_center_crop", expected=False)

    resample = _require_int(processor, "resample", minimum=RESAMPLE_BILINEAR, maximum=RESAMPLE_BILINEAR)
    rescale_factor = _require_number(processor, "rescale_factor", minimum=1e-9, maximum=1.0)
    if abs(rescale_factor - EXPECTED_RESCALE_FACTOR) > 1e-12:
        raise ValueError(f"Unsupported I-JEPA rescale_factor: {rescale_factor!r}")

    size = processor.get("size")
    if (
        not isinstance(size, dict)
        or set(size.keys()) != {"height", "width"}
        or type(size["height"]) is not int
        or type(size["width"]) is not int
        or size["height"] != image_h
        or size["width"] != image_w
    ):
        raise ValueError(
            f"I-JEPA processor size {size!r} does not match model image_size ({image_h}, {image_w})"
        )

    image_mean = _require_triple(processor, "image_mean", minimum=0.0, maximum=1.0)
    image_std = _require_triple(processor, "image_std", minimum=1e-6, maximum=1.0)
    for mean_v, std_v in zip(image_mean, image_std, strict=True):
        f_mean = np.float32(mean_v)
        f_std = np.float32(std_v)
        for sample in (np.float32(0.0), np.float32(1.0)):
            if not np.isfinite((sample - f_mean) / f_std):
                raise ValueError("I-JEPA image normalization overflows float32")

    return {
        "input_image_h": image_h,
        "input_image_w": image_w,
        "patch_h": patch_h,
        "patch_w": patch_w,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "num_patches": grid_rows * grid_cols,
        "num_channels": num_channels,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "head_dim": hidden_size // num_attention_heads,
        "qkv_bias": qkv_bias,
        "layer_norm_eps": layer_norm_eps,
        "image_mean": image_mean,
        "image_std": image_std,
        "rescale_factor": rescale_factor,
        "resample": resample,
    }


def weight_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    num_patches = cfg["num_patches"]
    patch_h = cfg["patch_h"]
    patch_w = cfg["patch_w"]
    qkv_bias = cfg["qkv_bias"]

    shapes: dict[str, tuple[int, ...]] = {
        "embeddings.patch_embeddings.projection.weight": (hidden, 3, patch_h, patch_w),
        "embeddings.patch_embeddings.projection.bias": (hidden,),
        "embeddings.position_embeddings": (1, num_patches, hidden),
        "layernorm.weight": (hidden,),
        "layernorm.bias": (hidden,),
    }
    for index in range(cfg["num_hidden_layers"]):
        layer = f"encoder.layer.{index}"
        shapes[f"{layer}.layernorm_before.weight"] = (hidden,)
        shapes[f"{layer}.layernorm_before.bias"] = (hidden,)
        for proj in ("query", "key", "value"):
            shapes[f"{layer}.attention.attention.{proj}.weight"] = (hidden, hidden)
            if qkv_bias:
                shapes[f"{layer}.attention.attention.{proj}.bias"] = (hidden,)
        shapes[f"{layer}.attention.output.dense.weight"] = (hidden, hidden)
        shapes[f"{layer}.attention.output.dense.bias"] = (hidden,)
        shapes[f"{layer}.layernorm_after.weight"] = (hidden,)
        shapes[f"{layer}.layernorm_after.bias"] = (hidden,)
        shapes[f"{layer}.intermediate.dense.weight"] = (inter, hidden)
        shapes[f"{layer}.intermediate.dense.bias"] = (inter,)
        shapes[f"{layer}.output.dense.weight"] = (hidden, inter)
        shapes[f"{layer}.output.dense.bias"] = (hidden,)
    return shapes


def load_weights(model_dir: Path, cfg: dict) -> dict[str, np.ndarray]:
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Required safetensors checkpoint is missing: {path}")
    expected = weight_shapes(cfg)
    with safe_open(path, framework="numpy") as checkpoint:
        actual_keys = set(checkpoint.keys())
        if actual_keys != expected.keys():
            missing = sorted(expected.keys() - actual_keys)
            extra = sorted(actual_keys - expected.keys())
            raise ValueError(
                f"I-JEPA checkpoint tensor names do not match config (missing={missing[:5]}, extra={extra[:5]})"
            )
        for name, shape in expected.items():
            info = checkpoint.get_slice(name)
            if tuple(info.get_shape()) != shape or info.get_dtype() != "F32":
                raise ValueError(
                    f"Invalid I-JEPA tensor {name}: expected F32 {shape}, got {info.get_dtype()} {tuple(info.get_shape())}"
                )
        weights = {name: checkpoint.get_tensor(name) for name in expected}
    for name, tensor in weights.items():
        if not np.isfinite(tensor).all():
            raise ValueError(f"I-JEPA tensor contains non-finite values: {name}")
    return weights
