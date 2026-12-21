# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

CHANNELS = (64, 64, 128, 128)
DESCRIPTOR_SIZE = 256
HEADS = 4
LAYERS = 9
HEIGHT = 480
WIDTH = 640
MAX_CANDIDATES = 2048


@dataclass(frozen=True)
class Config:
    height: int
    width: int
    keypoint_threshold: float
    depth_confidence: float
    width_confidence: float
    filter_threshold: float


def _unique_object(items):
    values = {}
    for key, value in items:
        if key in values:
            raise ValueError(f"Duplicate configuration key: {key}")
        values[key] = value
    return values


def _read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if type(value) is not dict:
        raise ValueError(f"{path.name} requires a JSON object")
    return value


def _same_value(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same_value(actual, wanted) for actual, wanted in zip(value, expected, strict=True)
        )
    return value == expected


def _fixed(config, values):
    for name, expected in values.items():
        if not _same_value(config.get(name, expected), expected):
            raise ValueError(f"Unsupported LightGlue configuration field: {name}")


def _probability(config, name, default):
    value = config.get(name, default)
    if type(value) not in (int, float) or not (0 < value < 1) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite probability strictly between zero and one")
    rounded = struct.unpack("f", struct.pack("f", value))[0]
    if not 0 < rounded < 1:
        raise ValueError(f"{name} rounds outside the supported FP32 probability interval")
    return float(value)


def read_config(directory: Path) -> Config:
    model = _read_object(directory / "config.json")
    processor = _read_object(directory / "preprocessor_config.json")
    detector = model.get("keypoint_detector_config")
    if model.get("model_type") != "lightglue" or type(detector) is not dict:
        raise ValueError("LightGlue requires a serialized SuperPoint detector configuration")
    _fixed(
        model,
        {
            "architectures": ["LightGlueForKeypointMatching"],
            "attention_bias": True,
            "head_dim": DESCRIPTOR_SIZE // HEADS,
            "descriptor_dim": DESCRIPTOR_SIZE,
            "hidden_size": DESCRIPTOR_SIZE,
            "hidden_act": "gelu",
            "intermediate_size": 2 * DESCRIPTOR_SIZE,
            "num_attention_heads": HEADS,
            "num_key_value_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "trust_remote_code": False,
        },
    )
    _fixed(
        detector,
        {
            "model_type": "superpoint",
            "encoder_hidden_sizes": list(CHANNELS),
            "decoder_hidden_size": 256,
            "descriptor_decoder_dim": DESCRIPTOR_SIZE,
            "keypoint_decoder_dim": 65,
            "border_removal_distance": 4,
            "nms_radius": 4,
            "max_keypoints": -1,
            "trust_remote_code": False,
        },
    )
    _fixed(
        processor,
        {
            "image_processor_type": "LightGlueImageProcessor",
            "do_grayscale": True,
            "do_rescale": True,
            "do_resize": True,
            "resample": 2,
            "rescale_factor": 1.0 / 255.0,
        },
    )
    size = processor.get("size", {"height": HEIGHT, "width": WIDTH})
    if (
        type(size) is not dict
        or set(size) != {"height", "width"}
        or type(size["height"]) is not int
        or type(size["width"]) is not int
        or size["height"] != HEIGHT
        or size["width"] != WIDTH
    ):
        raise ValueError(f"LightGlue requires the {HEIGHT}×{WIDTH} processor profile")
    return Config(
        HEIGHT,
        WIDTH,
        _probability(detector, "keypoint_threshold", 0.005),
        _probability(model, "depth_confidence", 0.95),
        _probability(model, "width_confidence", 0.99),
        _probability(model, "filter_threshold", 0.1),
    )
