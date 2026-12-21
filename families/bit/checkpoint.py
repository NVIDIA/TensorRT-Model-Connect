# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and FP32 tensor validation for BiT-50."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .support import ARCHITECTURE

SIDE = 448
STAGE_WIDTHS = (256, 512, 1024, 2048)
STAGE_DEPTHS = (3, 4, 6, 3)
STEM_WIDTH = 64
GROUPS = 32
CLASSES = 1000

MODEL_CONFIG = {
    "model_type": "bit",
    "architectures": [ARCHITECTURE],
    "conv_layer": "std_conv",
    "depths": list(STAGE_DEPTHS),
    "drop_path_rate": 0.0,
    "embedding_dynamic_padding": False,
    "embedding_size": STEM_WIDTH,
    "global_padding": None,
    "hidden_act": "relu",
    "hidden_sizes": list(STAGE_WIDTHS),
    "layer_type": "preactivation",
    "num_channels": 3,
    "num_groups": GROUPS,
    "output_stride": 32,
    "width_factor": 1,
}

PROCESSOR_CONFIG = {
    "crop_size": {"height": SIDE, "width": SIDE},
    "do_center_crop": True,
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "image_processor_type": "BitImageProcessor",
    "resample": 2,
    "rescale_factor": 1 / 255,
    "size": {"shortest_edge": SIDE},
}


def _match(expected, value) -> bool:
    if type(expected) is not type(value):
        return False
    if isinstance(expected, list):
        return len(expected) == len(value) and all(
            _match(left, right) for left, right in zip(expected, value)
        )
    if isinstance(expected, dict):
        return expected.keys() == value.keys() and all(
            _match(item, value[key]) for key, item in expected.items()
        )
    return expected == value


def _read_object(path: Path) -> dict:
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"{path.name} contains duplicate keys")
        return result

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise TypeError(f"{path.name} must be a JSON object")
    return data


def read_labels(model_dir: Path) -> list[str]:
    config = _read_object(model_dir / "config.json")
    processor = _read_object(model_dir / "preprocessor_config.json")
    # The qualified topology is the default BitConfig topology. The 448-pixel
    # bilinear processor overrides the Transformers defaults for these five fields.
    for name, actual, expected, required in (
        ("config.json", config, MODEL_CONFIG, {"model_type", "architectures"}),
        (
            "preprocessor_config.json",
            processor,
            PROCESSOR_CONFIG,
            {"crop_size", "size", "resample", "image_mean", "image_std"},
        ),
    ):
        for key, value in expected.items():
            if key in required and key not in actual:
                raise ValueError(f"Missing BiT-50 {name} field {key}")
            if not _match(value, actual.get(key, value)):
                raise ValueError(f"Unsupported BiT-50 {name} field {key}: expected {value!r}")

    labels = config.get("id2label")
    if not isinstance(labels, dict) or labels.keys() != {str(i) for i in range(CLASSES)}:
        raise ValueError("BiT-50 needs one label for each classifier output")
    ordered = [labels[str(i)] for i in range(CLASSES)]
    if any(not isinstance(label, str) or not label.strip() or "\0" in label for label in ordered):
        raise ValueError("BiT-50 class labels must be non-empty strings without NUL bytes")
    return ordered


class Weights:
    def __init__(self, tensors: dict):
        self._tensors = dict(tensors)
        self._engine_arrays: list[np.ndarray] = []

    def take(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        if name not in self._tensors:
            raise ValueError(f"BiT-50 checkpoint is missing {name}")
        tensor = self._tensors[name]
        if tensor.shape != shape:
            raise ValueError(f"BiT-50 {name} has shape {tensor.shape}; expected {shape}")
        if tensor.dtype != np.float32:
            raise ValueError(f"BiT-50 {name} must be FP32")
        if not np.isfinite(tensor).all():
            raise ValueError(f"BiT-50 {name} must be finite")
        del self._tensors[name]
        return np.ascontiguousarray(tensor)

    def retain(self, array: np.ndarray) -> np.ndarray:
        # TensorRT consumes the graph's weights during engine serialization.
        self._engine_arrays.append(array)
        return array

    def finish(self) -> None:
        if self._tensors:
            raise ValueError(f"Unexpected BiT-50 checkpoint tensors: {sorted(self._tensors)}")


def open_checkpoint(model_dir: Path) -> Weights:
    import torch
    from packaging.version import Version

    if Version(torch.__version__.split("+")[0]) < Version("2.10.0"):
        raise RuntimeError(
            "BiT-50 requires PyTorch 2.10 or newer for restricted checkpoint loading"
        )
    path = model_dir / "pytorch_model.bin"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or any(
        not isinstance(key, str)
        or not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.dtype != torch.float32
        for key, value in state.items()
    ):
        raise ValueError("BiT-50 checkpoint must contain a state dict of dense FP32 tensors")
    return Weights({key: value.detach().numpy() for key, value in state.items()})


def standardize(weight: np.ndarray, epsilon: float) -> np.ndarray:
    """Apply biased per-output variance, with one final rounding to FP32."""
    flat = weight.reshape(weight.shape[0], -1).astype(np.float64)
    centered = flat - flat.mean(axis=1, keepdims=True)
    variance = np.square(centered).mean(axis=1, keepdims=True)
    return (centered / np.sqrt(variance + epsilon)).reshape(weight.shape).astype(np.float32)
