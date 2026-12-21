# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the orientation classifier and fold its inference BatchNorm parameters."""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from tensorrt_model_connect.model_support import ModelMetadata

from .support import is_orientation_config

IMAGE_SIZE = 224
_PROCESSOR = {
    "image_processor_type": "PPLCNetImageProcessor",
    "image_mode": "BGR",
    "channel_first": False,
    "do_resize": True,
    "resize_short": 256,
    "size_divisor": 1,
    "resample": 2,
    "do_center_crop": True,
    "crop_size": IMAGE_SIZE,
    "do_rescale": True,
    "rescale_factor": 1.0 / 255.0,
    "do_normalize": True,
    "image_mean": [0.406, 0.456, 0.485],
    "image_std": [0.225, 0.224, 0.229],
}


def validate_checkpoint(model_dir: Path) -> None:
    config = _read_object(model_dir / "config.json")
    if not is_orientation_config(ModelMetadata(config, {})):
        raise ValueError("The PP-LCNet document orientation configuration is unsupported")
    processor = _read_object(model_dir / "preprocessor_config.json")
    for key, expected in _PROCESSOR.items():
        actual = processor.get(key, 1 if key == "size_divisor" else None)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Unsupported PP-LCNet processor field {key!r}")


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate PP-LCNet configuration field {key!r}")
        fields[key] = value
    return fields


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def fold_batchnorm(weight, gain, offset, mean, variance):
    if not np.all(np.isfinite(variance) & (variance >= 0)):
        raise ValueError("PP-LCNet BatchNorm running variance must be finite and nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        multiplier = gain.astype(np.float64) / np.sqrt(variance.astype(np.float64) + 1e-5)
        kernel = (weight * multiplier[:, None, None, None]).astype(np.float32)
        bias = (offset - mean * multiplier).astype(np.float32)
    if not (np.all(np.isfinite(kernel)) and np.all(np.isfinite(bias))):
        raise ValueError("PP-LCNet BatchNorm folding produced nonfinite parameters")
    return kernel, bias


class Checkpoint:
    def __init__(self, path: Path):
        self._weights = safe_open(path, framework="numpy")

    def tensor(self, name, shape):
        if name not in self._weights.keys():
            raise ValueError(f"Missing PP-LCNet weight {name!r}")
        header = self._weights.get_slice(name)
        if header.get_dtype() != "F32" or tuple(header.get_shape()) != shape:
            raise ValueError(f"PP-LCNet weight {name!r} must be FP32 with shape {shape}")
        value = self._weights.get_tensor(name)
        if not np.all(np.isfinite(value)):
            raise ValueError(f"PP-LCNet weight {name!r} contains nonfinite values")
        return value

    def normalized_convolution(self, prefix, shape):
        weight = self.tensor(f"{prefix}.convolution.weight", shape)
        gain, offset, mean, variance = (
            self.tensor(f"{prefix}.normalization.{name}", (shape[0],))
            for name in ("weight", "bias", "running_mean", "running_var")
        )
        return fold_batchnorm(weight, gain, offset, mean, variance)
