# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the supported ConvNeXt V2 Base classifier layout before building."""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

WIDTHS = (128, 256, 512, 1024)
DEPTHS = (3, 3, 27, 3)
IMAGE_SIZE = 384
CLASSES = 1000
MODEL_ID = "facebook/convnextv2-base-22k-384"
STEM = "convnextv2.embeddings"


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _read_object(path: Path):
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _require(raw, key, expected):
    value = raw.get(key)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"Unsupported ConvNeXt V2 {key}: {value!r}")


def _triple(raw, key, minimum, maximum):
    value = raw.get(key)
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(item) not in (int, float) or not minimum <= item <= maximum for item in value)
    ):
        raise ValueError(f"Invalid ConvNeXt V2 {key}")
    return value


def read_metadata(model_dir: Path):
    config = _read_object(model_dir / "config.json")
    for key, value in (
        ("model_type", "convnextv2"),
        ("architectures", ["ConvNextV2ForImageClassification"]),
        ("num_channels", 3),
        ("num_stages", 4),
        ("patch_size", 4),
        ("hidden_act", "gelu"),
        ("layer_norm_eps", 1e-12),
    ):
        _require(config, key, value)
    for key, layout in (("hidden_sizes", WIDTHS), ("depths", DEPTHS)):
        value = config.get(key)
        if value != list(layout) or any(type(item) is not int for item in value):
            raise ValueError(f"Unsupported ConvNeXt V2 {key}")
    labels_by_id = config.get("id2label")
    ids = [str(index) for index in range(CLASSES)]
    if (
        not isinstance(labels_by_id, dict)
        or labels_by_id.keys() != set(ids)
        or any(not isinstance(label, str) or not label for label in labels_by_id.values())
    ):
        raise ValueError("ConvNeXt V2 id2label must name all 1000 classes")

    processor = _read_object(model_dir / "preprocessor_config.json")
    for key, value in (
        ("image_processor_type", "ConvNextImageProcessor"),
        ("resample", 3),
        ("do_resize", True),
        ("do_rescale", True),
        ("do_normalize", True),
        ("rescale_factor", 1 / 255),
    ):
        _require(processor, key, value)
    size = processor.get("size")
    if (
        not isinstance(size, dict)
        or type(size.get("shortest_edge")) is not int
        or size != {"shortest_edge": IMAGE_SIZE}
    ):
        raise ValueError("ConvNeXt V2 processor size must be 384")
    return {
        "input_image_h": IMAGE_SIZE,
        "input_image_w": IMAGE_SIZE,
        "image_mean": _triple(processor, "image_mean", 0, 1),
        "image_std": _triple(processor, "image_std", 1e-6, 1),
        "resample": 3,
        "num_classes": CLASSES,
        "labels": [labels_by_id[index] for index in ids],
        "vocabulary_id": MODEL_ID,
    }


def weight_shapes():
    shapes = {}

    def pair(prefix, weight, bias):
        shapes[f"{prefix}.weight"] = weight
        shapes[f"{prefix}.bias"] = bias

    pair(f"{STEM}.patch_embeddings", (WIDTHS[0], 3, 4, 4), (WIDTHS[0],))
    pair(f"{STEM}.layernorm", (WIDTHS[0],), (WIDTHS[0],))
    for stage, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
        prefix = f"convnextv2.encoder.stages.{stage}"
        if stage:
            previous = WIDTHS[stage - 1]
            pair(f"{prefix}.downsampling_layer.0", (previous,), (previous,))
            pair(f"{prefix}.downsampling_layer.1", (width, previous, 2, 2), (width,))
        for index in range(depth):
            block = f"{prefix}.layers.{index}"
            expand = width * 4
            pair(f"{block}.dwconv", (width, 1, 7, 7), (width,))
            pair(f"{block}.layernorm", (width,), (width,))
            pair(f"{block}.pwconv1", (expand, width), (expand,))
            pair(f"{block}.grn", (1, 1, 1, expand), (1, 1, 1, expand))
            pair(f"{block}.pwconv2", (width, expand), (width,))
    pair("convnextv2.layernorm", (WIDTHS[-1],), (WIDTHS[-1],))
    pair("classifier", (CLASSES, WIDTHS[-1]), (CLASSES,))
    return shapes


def load_weights(model_dir: Path):
    expected = weight_shapes()
    with safe_open(model_dir / "model.safetensors", framework="numpy") as checkpoint:
        if set(checkpoint.keys()) != expected.keys():
            raise ValueError("ConvNeXt V2 checkpoint tensor names do not match the Base layout")
        for name, shape in expected.items():
            info = checkpoint.get_slice(name)
            if tuple(info.get_shape()) != shape or info.get_dtype() != "F32":
                raise ValueError(f"Invalid ConvNeXt V2 tensor shape or dtype: {name}")
        weights = {name: checkpoint.get_tensor(name) for name in expected}
    for name, weight in weights.items():
        if not np.isfinite(weight).all():
            raise ValueError(f"ConvNeXt V2 tensor has nonfinite values: {name}")
    return weights
