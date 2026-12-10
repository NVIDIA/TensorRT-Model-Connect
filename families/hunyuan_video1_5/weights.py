# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint readers and configuration validators for HunyuanVideo 1.5."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import BinaryIO

import numpy as np


@dataclass(frozen=True)
class TextEncoderConfig:
    vocab_size: int
    hidden: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate: int
    rope_theta: float
    eps: float


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate HunyuanVideo 1.5 JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"HunyuanVideo 1.5 checkpoint is missing {path}")
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


_ALLOWED_SAFETENSORS_DTYPES = frozenset({"F32", "F16", "BF16"})


def read_safetensors(
    directory: Path,
    prefixes: tuple[str, ...] = (),
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, np.ndarray]:
    """Validate safetensors headers and read floating-point tensors without re-rounding BF16."""
    import ml_dtypes  # noqa: F401
    from safetensors import safe_open

    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors files in {directory}")
    header_meta: dict[str, tuple[Path, tuple[int, ...], str]] = {}
    for path in files:
        with safe_open(str(path), framework="numpy") as handle:
            for key in handle.keys():
                if prefixes and not key.startswith(prefixes):
                    continue
                if key in header_meta:
                    raise ValueError(f"duplicate tensor {key!r} in {directory}")
                sl = handle.get_slice(key)
                dtype_name = sl.get_dtype()
                if dtype_name not in _ALLOWED_SAFETENSORS_DTYPES:
                    raise ValueError(
                        f"HunyuanVideo 1.5 tensor {key!r} has unsupported dtype {dtype_name!r}"
                    )
                shape = tuple(sl.get_shape())
                if expected_shapes is not None and key in expected_shapes:
                    if shape != tuple(expected_shapes[key]):
                        raise ValueError(
                            f"tensor {key!r} has shape {shape}, expected {tuple(expected_shapes[key])}"
                        )
                header_meta[key] = (path, shape, dtype_name)
    if not header_meta:
        raise ValueError(f"no tensors matching {prefixes} in {directory}")
    if expected_shapes is not None:
        missing = sorted(set(expected_shapes) - set(header_meta))
        if missing:
            raise KeyError(f"HunyuanVideo 1.5 checkpoint is missing tensor {missing[0]!r}")
    weights: dict[str, np.ndarray] = {}
    for path in files:
        with safe_open(str(path), framework="numpy") as handle:
            for key in handle.keys():
                if key in header_meta:
                    weights[key] = handle.get_tensor(key)
    return weights


def take(weights: dict[str, np.ndarray], name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return one floating-point tensor after verifying its exact stored shape and dtype."""
    import ml_dtypes

    if name not in weights:
        raise KeyError(f"HunyuanVideo 1.5 checkpoint is missing tensor {name!r}")
    array = weights[name]
    if array.dtype not in (np.float32, np.float16, ml_dtypes.bfloat16):
        raise ValueError(f"tensor {name!r} has unsupported dtype {array.dtype}")
    if tuple(array.shape) != tuple(shape):
        raise ValueError(f"tensor {name!r} has shape {tuple(array.shape)}, expected {tuple(shape)}")
    return array


def write_plan(output: BinaryIO, plan) -> None:
    """Write a serialized engine while rejecting any short write."""
    data = memoryview(plan)
    if output.write(data) != data.nbytes:
        raise OSError("short write while serializing a HunyuanVideo 1.5 engine")


def _positive_int(value: object, key: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"HunyuanVideo 1.5 {key} must be a positive integer")
    return value


def _positive_fp32(value: object, key: str) -> float:
    max_f32 = float(np.finfo(np.float32).max)
    if type(value) not in (int, float) or not 0 < value <= max_f32 or np.float32(value) == 0:
        raise ValueError(f"HunyuanVideo 1.5 {key} must be positive and representable in FP32")
    return float(value)


def vae_latent_multiplier(scale: object) -> float:
    """Validate the reciprocal of the VAE scaling factor for FP32 multiplication."""
    message = "HunyuanVideo 1.5 VAE scaling_factor must have a finite, nonzero FP32 reciprocal"
    if type(scale) not in (int, float) or not 0 < scale <= float(np.finfo(np.float64).max):
        raise ValueError(message)
    reciprocal = 1.0 / scale
    if (
        not math.isfinite(reciprocal)
        or reciprocal > float(np.finfo(np.float32).max)
        or np.float32(reciprocal) == 0
    ):
        raise ValueError(message)
    return float(reciprocal)


def validate_byt5_config(config: dict) -> None:
    for key in ("vocab_size", "num_layers", "d_model", "num_heads", "d_kv", "d_ff"):
        _positive_int(config[key], key)
    buckets = _positive_int(
        config["relative_attention_num_buckets"], "relative_attention_num_buckets"
    )
    distance = _positive_int(
        config["relative_attention_max_distance"], "relative_attention_max_distance"
    )
    if buckets < 4 or buckets % 2:
        raise ValueError(
            "HunyuanVideo 1.5 relative_attention_num_buckets must be even and at least four"
        )
    if distance <= buckets // 4:
        raise ValueError("HunyuanVideo 1.5 relative_attention_max_distance is too small")
    _positive_fp32(config["layer_norm_epsilon"], "layer_norm_epsilon")


def validate_vae_config(config: dict) -> float:
    latent = _positive_int(config["latent_channels"], "latent_channels")
    spatial = _positive_int(config["spatial_compression_ratio"], "spatial_compression_ratio")
    temporal = _positive_int(config["temporal_compression_ratio"], "temporal_compression_ratio")
    _positive_int(config["out_channels"], "out_channels")
    _positive_int(config["layers_per_block"], "layers_per_block")
    matches = config["upsample_match_channel"]
    if type(matches) is not bool:
        raise ValueError("HunyuanVideo 1.5 upsample_match_channel must be boolean")
    blocks = config["block_out_channels"]
    if (
        not isinstance(blocks, list)
        or not blocks
        or any(type(c) is not int or c <= 0 for c in blocks)
        or spatial != 2 ** (len(blocks) - 1)
        or (temporal & (temporal - 1)) != 0
        or temporal > spatial
        or blocks[-1] % latent
    ):
        raise ValueError("HunyuanVideo 1.5 VAE has invalid block_out_channels or compression")
    dec_blocks = list(reversed(blocks))
    spatial_steps = len(blocks) - 1
    temporal_steps = int(round(math.log2(temporal)))
    for index in range(spatial_steps):
        in_c = dec_blocks[index]
        out_c = dec_blocks[index + 1] if matches else in_c
        temporal_up = index < temporal_steps
        factor = 8 if temporal_up else 4
        if (factor * out_c) % in_c != 0:
            raise ValueError("HunyuanVideo 1.5 VAE upsample channels have an invalid repeat factor")
        repeats = (factor * out_c) // in_c
        if temporal_up and (repeats % 2 != 0 or in_c % 8 != 0):
            raise ValueError(
                "HunyuanVideo 1.5 VAE temporal upsample channels must allow half-repeat shortcuts"
            )
    return vae_latent_multiplier(config["scaling_factor"])


def validate_text_encoder_config(raw: dict) -> TextEncoderConfig:
    if raw.get("model_type") != "qwen2_5_vl_text":
        raise ValueError(f"unsupported text encoder model_type {raw.get('model_type')!r}")
    layer_types = raw.get("layer_types")
    rotary = raw.get("rope_scaling")
    if (
        raw.get("hidden_act") != "silu"
        or not isinstance(layer_types, list)
        or not layer_types
        or any(layer != "full_attention" for layer in layer_types)
        or not isinstance(rotary, dict)
        or rotary.get("rope_type") != "default"
    ):
        raise ValueError("unsupported HunyuanVideo 1.5 Qwen2.5-VL text configuration")
    integral = (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
    )
    if any(type(raw.get(key)) is not int or raw[key] <= 0 for key in integral):
        raise ValueError("invalid HunyuanVideo 1.5 Qwen2.5-VL integer dimension")
    if len(layer_types) != raw["num_hidden_layers"]:
        raise ValueError("Qwen2.5-VL layer_types length must match num_hidden_layers")
    for key in ("rope_theta", "rms_norm_eps"):
        value = raw.get(key)
        if type(value) not in (int, float) or not (0 < value < math.inf):
            raise ValueError(f"invalid HunyuanVideo 1.5 Qwen2.5-VL {key}")
    if (
        raw["rms_norm_eps"] > float(np.finfo(np.float32).max)
        or np.float32(raw["rms_norm_eps"]) == 0
    ):
        raise ValueError("Qwen2.5-VL rms_norm_eps must be representable in FP32")
    config = TextEncoderConfig(
        vocab_size=int(raw["vocab_size"]),
        hidden=int(raw["hidden_size"]),
        num_layers=int(raw["num_hidden_layers"]),
        num_heads=int(raw["num_attention_heads"]),
        num_kv_heads=int(raw["num_key_value_heads"]),
        head_dim=int(raw["hidden_size"]) // int(raw["num_attention_heads"]),
        intermediate=int(raw["intermediate_size"]),
        rope_theta=float(raw["rope_theta"]),
        eps=float(raw["rms_norm_eps"]),
    )
    if config.num_layers < 3 or config.num_heads * config.head_dim != config.hidden:
        raise ValueError("Qwen2.5-VL attention width must equal hidden_size")
    if config.num_heads % config.num_kv_heads or config.head_dim % 2:
        raise ValueError("unsupported Qwen2.5-VL attention head layout")
    return config


def validate_transformer_config(c: dict) -> None:
    if (
        c.get("_class_name") != "HunyuanVideo15Transformer3DModel"
        or c.get("patch_size") != 1
        or c.get("patch_size_t") != 1
        or c.get("qk_norm") != "rms_norm"
        or c.get("task_type") != "t2v"
        or c.get("use_meanflow") is not False
    ):
        raise ValueError("unsupported HunyuanVideo 1.5 transformer configuration")
    keys = (
        "in_channels",
        "out_channels",
        "num_attention_heads",
        "attention_head_dim",
        "num_layers",
        "num_refiner_layers",
        "text_embed_dim",
        "text_embed_2_dim",
        "image_embed_dim",
    )
    if any(type(c.get(key)) is not int or c[key] <= 0 for key in keys):
        raise ValueError("HunyuanVideo 1.5 transformer dimensions must be positive integers")
    if c["in_channels"] != 2 * c["out_channels"] + 1:
        raise ValueError("HunyuanVideo 1.5 transformer in_channels must equal 2 * out_channels + 1")
    axes = c.get("rope_axes_dim")
    if (
        not isinstance(axes, (tuple, list))
        or len(axes) != 3
        or any(type(d) is not int or d <= 0 or d % 2 for d in axes)
        or sum(axes) != c["attention_head_dim"]
    ):
        raise ValueError(
            "HunyuanVideo 1.5 rotary dimensions must be three even widths summing to head_dim"
        )
    theta, ratio = c.get("rope_theta"), c.get("mlp_ratio")
    if not all(type(v) in (int, float) and 0 < v < math.inf for v in (theta, ratio)):
        raise ValueError("HunyuanVideo 1.5 rotary base and MLP ratio must be positive and finite")
    inner = c["num_attention_heads"] * c["attention_head_dim"] * ratio
    if not 0 < inner <= 2**31 - 1 or int(inner) != inner:
        raise ValueError("HunyuanVideo 1.5 MLP width must be a positive integer")
