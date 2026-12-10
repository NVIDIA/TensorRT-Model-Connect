# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint readers for the HunyuanImage 2.1 diffusers snapshot."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import BinaryIO

import numpy as np


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate HunyuanImage JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"HunyuanImage 2.1 checkpoint is missing {path}")
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def read_safetensors(directory: Path, prefixes: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Read every tensor whose name starts with one of ``prefixes`` in its stored dtype.

    BF16 tensors stay BF16, so the engines carry the checkpoint's values without a round trip
    through another precision.
    """
    # Registers bfloat16 with NumPy; safetensors needs it to return BF16 arrays.
    import ml_dtypes  # noqa: F401
    from safetensors import safe_open

    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors files in {directory}")
    weights: dict[str, np.ndarray] = {}
    for path in files:
        with safe_open(str(path), framework="numpy") as handle:
            for key in handle.keys():
                if prefixes and not key.startswith(prefixes):
                    continue
                if key in weights:
                    raise ValueError(f"duplicate tensor {key!r} in {directory}")
                weights[key] = handle.get_tensor(key)
    if not weights:
        raise ValueError(f"no tensors named {prefixes} in {directory}")
    return weights


def take(weights: dict[str, np.ndarray], name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return one tensor after checking that the checkpoint stores the expected shape."""
    if name not in weights:
        raise KeyError(f"HunyuanImage 2.1 checkpoint is missing tensor {name!r}")
    array = weights[name]
    if tuple(array.shape) != tuple(shape):
        raise ValueError(f"tensor {name!r} has shape {tuple(array.shape)}, expected {tuple(shape)}")
    return array


def write_plan(output: BinaryIO, plan) -> None:
    """Write a serialized engine without accepting an incomplete stream write."""
    data = memoryview(plan)
    if output.write(data) != data.nbytes:
        raise OSError("short write while serializing a HunyuanImage engine")


def vae_latent_multiplier(scale) -> float:
    """Validate the reciprocal that the decoder stores as an FP32 constant."""
    message = "HunyuanImage VAE scaling_factor must have a finite, nonzero FP32 reciprocal"
    if type(scale) not in (int, float) or not 0 < scale <= np.finfo(np.float64).max:
        raise ValueError(message)
    reciprocal = 1.0 / scale
    if (
        not math.isfinite(reciprocal)
        or reciprocal > float(np.finfo(np.float32).max)
        or np.float32(reciprocal) == 0
    ):
        raise ValueError(message)
    return reciprocal


def _positive_int(value, key):
    if type(value) is not int or value <= 0:
        raise ValueError(f"HunyuanImage {key} must be a positive integer")
    return value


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
            "HunyuanImage relative_attention_num_buckets must be even and at least four"
        )
    if distance <= buckets // 4:
        raise ValueError("HunyuanImage relative_attention_max_distance is too small")
    eps = config["layer_norm_epsilon"]
    if (
        type(eps) not in (int, float)
        or not 0 < eps <= float(np.finfo(np.float32).max)
        or np.float32(eps) == 0
    ):
        raise ValueError(
            "HunyuanImage layer_norm_epsilon must be positive and representable in FP32"
        )


def validate_vae_config(config: dict) -> float:
    latent = _positive_int(config["latent_channels"], "latent_channels")
    factor = _positive_int(config["spatial_compression_ratio"], "spatial_compression_ratio")
    _positive_int(config["out_channels"], "out_channels")
    _positive_int(config["layers_per_block"], "layers_per_block")
    matches = config["upsample_match_channel"]
    if type(matches) is not bool:
        raise ValueError("HunyuanImage upsample_match_channel must be boolean")
    blocks = config["block_out_channels"]
    if (
        not isinstance(blocks, list)
        or not blocks
        or any(type(c) is not int or c <= 0 or c % 32 for c in blocks)
        or factor != 2 ** (len(blocks) - 1)
        or blocks[-1] % latent
    ):
        raise ValueError("HunyuanImage VAE has invalid block_out_channels or compression")
    if matches and any(4 * smaller % larger for smaller, larger in zip(blocks, blocks[1:])):
        raise ValueError("HunyuanImage VAE upsample channels have an invalid repeat factor")
    return vae_latent_multiplier(config["scaling_factor"])
