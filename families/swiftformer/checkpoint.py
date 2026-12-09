# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint contract for the SwiftFormer XS classifier."""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

MODEL_ID = "MBZUAI/swiftformer-xs"
IMAGE_SIZE = 224
CLASSES = 1000
WIDTHS = (48, 56, 112, 220)
DEPTHS = (3, 3, 6, 4)
EPSILON = 1e-5
STEM = "swiftformer.patch_embed.patch_embedding"
ENCODER = "swiftformer.encoder.network"


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _read(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _require(raw, key, expected, *, default=None):
    value = raw.get(key, default)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"Unsupported SwiftFormer {key}: {value!r}")
    if isinstance(expected, list) and any(
        type(a) is not type(b) for a, b in zip(value, expected, strict=True)
    ):
        raise ValueError(f"Invalid SwiftFormer {key} entries")


def _rgb_statistics(processor, key, minimum):
    values = processor.get(key)
    if values is None:
        values = [0.5] * 3
    elif type(values) in (int, float):
        values = [values] * 3
    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(type(value) not in (int, float) or not minimum <= value <= 1 for value in values)
    ):
        raise ValueError(f"Invalid SwiftFormer {key}")
    return values


def read_metadata(model_dir: Path):
    raw = _read(model_dir / "config.json")
    _require(raw, "model_type", "swiftformer")
    _require(raw, "architectures", ["SwiftFormerForImageClassification"])
    # The architecture settings below are also the Transformers defaults.
    for key, value in {
        "num_channels": 3,
        "embed_dims": list(WIDTHS),
        "depths": list(DEPTHS),
        "downsamples": [True] * 4,
        "down_patch_size": 3,
        "down_stride": 2,
        "down_pad": 1,
        "batch_norm_eps": EPSILON,
        "mlp_ratio": 4,
        "hidden_act": "gelu",
        "use_layer_scale": True,
    }.items():
        _require(raw, key, value, default=value)

    ids = [str(index) for index in range(CLASSES)]
    labels = raw.get("id2label")
    if (
        not isinstance(labels, dict)
        or labels.keys() != set(ids)
        or any(not isinstance(label, str) or not label for label in labels.values())
    ):
        raise ValueError("SwiftFormer id2label must name all 1000 classes")

    processor = _read(model_dir / "preprocessor_config.json")
    size = processor.get("size")
    if size is not None:
        if type(size) is int:
            size = {"height": size, "width": size}
        if size != {"height": IMAGE_SIZE, "width": IMAGE_SIZE} or any(
            type(dimension) is not int for dimension in size.values()
        ):
            raise ValueError(f"Unsupported SwiftFormer processor size: {size!r}")
    _require(processor, "do_resize", True, default=True)
    _require(processor, "do_normalize", True, default=True)
    # These are the ViTImageProcessor defaults used by the legacy checkpoint.
    _require(processor, "image_processor_type", "ViTImageProcessor", default="ViTImageProcessor")
    _require(processor, "resample", 2, default=2)
    _require(processor, "do_rescale", True, default=True)
    _require(processor, "rescale_factor", 1 / 255, default=1 / 255)
    return {
        "input_image_h": IMAGE_SIZE,
        "input_image_w": IMAGE_SIZE,
        "image_mean": _rgb_statistics(processor, "image_mean", 0),
        "image_std": _rgb_statistics(processor, "image_std", 1e-6),
        "resample": 2,
        "num_classes": CLASSES,
        "labels": [labels[index] for index in ids],
        "vocabulary_id": MODEL_ID,
    }


def weight_shapes():
    shapes = {}

    def affine(prefix, shape):
        shapes[f"{prefix}.weight"] = shape
        shapes[f"{prefix}.bias"] = (shape[0],)

    def norm(prefix, channels):
        affine(prefix, (channels,))
        shapes[f"{prefix}.running_mean"] = (channels,)
        shapes[f"{prefix}.running_var"] = (channels,)

    def local(prefix, width, hidden):
        affine(f"{prefix}.depth_wise_conv", (width, 1, 3, 3))
        norm(f"{prefix}.norm", width)
        affine(f"{prefix}.point_wise_conv1", (hidden, width, 1, 1))
        affine(f"{prefix}.point_wise_conv2", (width, hidden, 1, 1))
        shapes[f"{prefix}.layer_scale"] = (width, 1, 1)

    affine(f"{STEM}.0", (24, 3, 3, 3))
    norm(f"{STEM}.1", 24)
    affine(f"{STEM}.3", (48, 24, 3, 3))
    norm(f"{STEM}.4", 48)
    for index, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
        if index:
            downsample = f"{ENCODER}.{2 * index - 1}"
            affine(f"{downsample}.proj", (width, WIDTHS[index - 1], 3, 3))
            norm(f"{downsample}.norm", width)
        stage = f"{ENCODER}.{2 * index}.blocks"
        for block in range(depth - 1):
            local(f"{stage}.{block}", width, 4 * width)
        attention = f"{stage}.{depth - 1}"
        local(f"{attention}.local_representation", width, width)
        for projection in ("to_query", "to_key", "proj", "final"):
            affine(f"{attention}.attn.{projection}", (width, width))
        shapes[f"{attention}.attn.w_g"] = (width, 1)
        norm(f"{attention}.linear.norm1", width)
        affine(f"{attention}.linear.fc1", (4 * width, width, 1, 1))
        affine(f"{attention}.linear.fc2", (width, 4 * width, 1, 1))
        for scale in (1, 2):
            shapes[f"{attention}.layer_scale_{scale}"] = (width, 1, 1)
    norm("norm", WIDTHS[-1])
    affine("head", (CLASSES, WIDTHS[-1]))
    affine("dist_head", (CLASSES, WIDTHS[-1]))
    return shapes


def load_weights(model_dir: Path):
    shapes = weight_shapes()
    counters = {
        name.removesuffix(".running_var") + ".num_batches_tracked"
        for name in shapes
        if name.endswith(".running_var")
    }
    with safe_open(model_dir / "model.safetensors", framework="numpy") as checkpoint:
        keys = set(checkpoint.keys())
        if not shapes.keys() <= keys <= shapes.keys() | counters:
            raise ValueError("SwiftFormer tensor names do not match the XS layout")
        weights = {}
        for name, shape in shapes.items():
            info = checkpoint.get_slice(name)
            if tuple(info.get_shape()) != shape or info.get_dtype() != "F32":
                raise ValueError(f"Invalid SwiftFormer tensor shape or dtype: {name}")
            array = checkpoint.get_tensor(name)
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite SwiftFormer tensor: {name}")
            if name.endswith(".running_var") and (array < 0).any():
                raise ValueError(f"Negative SwiftFormer variance: {name}")
            weights[name] = array
    return weights


def batch_norm_affine(weights, prefix):
    # Fold the inference affine in float64 and round the final parameters to FP32.
    gain = weights[f"{prefix}.weight"].astype(np.float64) / np.sqrt(
        weights[f"{prefix}.running_var"].astype(np.float64) + EPSILON
    )
    bias = weights[f"{prefix}.bias"] - gain * weights[f"{prefix}.running_mean"]
    return gain, bias


def fold_batch_norm(weights, convolution, normalization):
    gain, bias = batch_norm_affine(weights, normalization)
    kernel = weights[f"{convolution}.weight"] * gain[:, None, None, None]
    offset = weights[f"{convolution}.bias"] * gain + bias
    return _float32(kernel), _float32(offset)


def _float32(values):
    if np.max(np.abs(values)) > np.finfo(np.float32).max:
        raise ValueError("SwiftFormer folded parameters exceed FP32")
    return np.ascontiguousarray(values, dtype=np.float32)
