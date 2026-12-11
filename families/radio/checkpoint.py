# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the C-RADIO checkpoint and prepare its fixed-resolution constants."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe


IMAGE_SIZE = 432
PATCH_SIZE = 16
GRID = IMAGE_SIZE // PATCH_SIZE
PATCH_TOKENS = GRID * GRID
HIDDEN = 1280
HEADS = 16
LAYERS = 32
MLP_WIDTH = 5120
PREFIX_TOKENS = 16
POSITION_GRID = 128
SUMMARY_INDICES = (0, 1, 2)


def interpolate_positions(table: np.ndarray, grid: int) -> np.ndarray:
    """Bilinear position interpolation with aligned corner centers."""
    if table.ndim != 3 or table.shape[0] != 1:
        raise ValueError("C-RADIO position table must have shape [1, patches, width]")
    side = math.isqrt(table.shape[1])
    if side == 0 or side * side != table.shape[1] or grid < 2:
        raise ValueError("C-RADIO positions require a square grid and at least two output cells")
    scale = np.float32((side - 1) / (grid - 1))
    positions = np.arange(grid, dtype=np.float32) * scale
    lower = positions.astype(np.intp)
    upper = np.minimum(lower + 1, side - 1)
    fraction = (positions - lower.astype(np.float32))[:, None, None]
    source = table.reshape(side, side, -1)
    rows = source[lower] + (source[upper] - source[lower]) * fraction
    fraction = fraction.swapaxes(0, 1)
    values = rows[:, lower] + (rows[:, upper] - rows[:, lower]) * fraction
    return np.ascontiguousarray(values.reshape(grid * grid, -1))


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"C-RADIO config contains duplicate key: {name}")
        result[name] = value
    return result


def validate_input_conditioner(mean: np.ndarray, std: np.ndarray) -> None:
    if not (np.all((0.0 <= mean) & (mean <= 1.0)) and np.all((1e-6 <= std) & (std <= 1.0))):
        raise ValueError("C-RADIO input conditioning requires RGB mean and std in valid ranges")


def _matches(config: dict, expected: dict) -> bool:
    return all(
        key in config and type(config[key]) is type(value) and config[key] == value
        for key, value in expected.items()
    )


def validate_config(config: dict) -> None:
    required = {
        "patch_size": PATCH_SIZE,
        "max_resolution": POSITION_GRID * PATCH_SIZE,
        "preferred_resolution": [IMAGE_SIZE, IMAGE_SIZE],
        "adaptor_names": None,
        "vitdet_window_size": None,
    }
    args = {
        "pretrained": False,
        "model_norm": False,
        "cls_token_per_teacher": True,
        "cpe_max_size": POSITION_GRID * PATCH_SIZE,
        "register_multiple": PREFIX_TOKENS,
        "spectral_reparam": False,
        "model_kwargs": {},
        "in_chans": None,
        "input_size": None,
        "initial_checkpoint": "",
        "dtype": "float32",
    }
    if (
        not isinstance(config, dict)
        or describe(ModelMetadata(config, {})) is None
        or not _matches(config, required)
        or any(type(side) is not int for side in config["preferred_resolution"])
        or not _matches(config["args"], args)
    ):
        raise ValueError("Expected the released nvidia/C-RADIO ViT-H/16 configuration")


def _shapes() -> dict[str, tuple[int, ...]]:
    shapes = {
        "input_conditioner.norm_mean": (3, 1, 1),
        "input_conditioner.norm_std": (3, 1, 1),
        "model.patch_generator.cls_token.token": (PREFIX_TOKENS, HIDDEN),
        "model.patch_generator.embedder.weight": (HIDDEN, 3 * PATCH_SIZE**2),
        "model.patch_generator.pos_embed": (1, POSITION_GRID**2, HIDDEN),
    }
    block_shapes = {
        "attn.qkv.weight": (3 * HIDDEN, HIDDEN),
        "attn.qkv.bias": (3 * HIDDEN,),
        "attn.proj.weight": (HIDDEN, HIDDEN),
        "attn.proj.bias": (HIDDEN,),
        "mlp.fc1.weight": (MLP_WIDTH, HIDDEN),
        "mlp.fc1.bias": (MLP_WIDTH,),
        "mlp.norm.weight": (MLP_WIDTH,),
        "mlp.norm.bias": (MLP_WIDTH,),
        "mlp.fc2.weight": (HIDDEN, MLP_WIDTH),
        "mlp.fc2.bias": (HIDDEN,),
        "norm1.weight": (HIDDEN,),
        "norm1.bias": (HIDDEN,),
        "norm2.weight": (HIDDEN,),
        "norm2.bias": (HIDDEN,),
    }
    for index in range(LAYERS):
        shapes.update({f"model.blocks.{index}.{key}": shape for key, shape in block_shapes.items()})
    return shapes


def load_checkpoint(model_dir: Path) -> dict[str, np.ndarray]:
    config = json.loads(
        (model_dir / "config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    validate_config(config)

    shapes = _shapes()
    prefix = "radio_model."
    with safe_open(model_dir / "model.safetensors", framework="np") as reader:
        if set(reader.keys()) != {prefix + name for name in (*shapes, "summary_idxs")}:
            raise ValueError("C-RADIO checkpoint keys disagree with the released topology")
        for name, shape in shapes.items():
            info = reader.get_slice(prefix + name)
            if tuple(info.get_shape()) != shape or info.get_dtype() != "F32":
                raise ValueError(f"C-RADIO checkpoint has an invalid tensor: {name}")
        summary = reader.get_slice(prefix + "summary_idxs")
        if summary.get_shape() != [len(SUMMARY_INDICES)] or summary.get_dtype() != "I64":
            raise ValueError("C-RADIO checkpoint has invalid summary indices")
        if tuple(reader.get_tensor(prefix + "summary_idxs")) != SUMMARY_INDICES:
            raise ValueError("C-RADIO checkpoint must select class tokens 0, 1 and 2")
        weights = {name: reader.get_tensor(prefix + name) for name in shapes}

    for name, tensor in weights.items():
        if not np.isfinite(tensor).all():
            raise ValueError(f"C-RADIO checkpoint has non-finite values: {name}")
    validate_input_conditioner(
        weights["input_conditioner.norm_mean"], weights["input_conditioner.norm_std"]
    )
    position_key = "model.patch_generator.pos_embed"
    weights[position_key] = interpolate_positions(weights[position_key], GRID)
    return weights
