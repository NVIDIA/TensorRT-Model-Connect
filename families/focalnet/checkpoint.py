# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and read the FocalNet Tiny checkpoint."""

import json
from pathlib import Path

IMAGE_SIZE = 224
RESIZE_SIZE = 256
CLASSES = 1000
MODEL_ID = "microsoft/focalnet-tiny"
WIDTHS = (96, 192, 384, 768)
DEPTHS = (2, 2, 6, 2)
KERNELS = (3, 5)
EPSILON = 1e-5
PATCH = "focalnet.embeddings"
ENCODER = "focalnet.encoder.stages"

# Inference topology defaults for FocalNetConfig in Transformers 5.2.0.
_TOPOLOGY = {
    "use_conv_embed": False,
    "use_layerscale": False,
    "use_post_layernorm": False,
    "use_post_layernorm_in_modulation": False,
    "normalize_modulator": False,
    "embed_dim": WIDTHS[0],
    "hidden_sizes": [*WIDTHS[1:], WIDTHS[-1]],
    "depths": list(DEPTHS),
    "focal_levels": [len(KERNELS)] * len(DEPTHS),
    "focal_windows": [KERNELS[0]] * len(DEPTHS),
    "num_channels": 3,
    "patch_size": 4,
    "image_size": IMAGE_SIZE,
    "hidden_act": "gelu",
    "layer_norm_eps": EPSILON,
    "mlp_ratio": 4.0,
}
# These BitImageProcessor defaults match the checkpoint's preprocessing.
_PROCESSOR_DEFAULTS = {
    "do_resize": True,
    "do_center_crop": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
    "crop_size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    "rescale_factor": 1 / 255,
}
_PROCESSOR_REQUIRED = {
    "image_processor_type": "BitImageProcessor",
    "resample": 2,
    "size": {"shortest_edge": RESIZE_SIZE},
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_object(path: Path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return value


def _matches(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(item, target) for item, target in zip(value, expected, strict=True)
        )
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _matches(value[key], target) for key, target in expected.items()
        )
    return value == expected


def _require_fields(value, fields, source):
    for key, expected in fields.items():
        if not _matches(value.get(key), expected):
            raise ValueError(f"Unsupported FocalNet {source} {key}: {value.get(key)!r}")


def read_metadata(model_dir: Path):
    config = _read_object(model_dir / "config.json")
    _require_fields(
        config,
        {"model_type": "focalnet", "architectures": ["FocalNetForImageClassification"]},
        "config",
    )
    _require_fields(_TOPOLOGY | config, _TOPOLOGY, "config")
    labels = config.get("id2label")
    ids = [str(index) for index in range(CLASSES)]
    if (
        not isinstance(labels, dict)
        or labels.keys() != set(ids)
        or any(
            not isinstance(label, str) or not label or "\0" in label for label in labels.values()
        )
    ):
        raise ValueError("FocalNet id2label must name every class")
    processor = _read_object(model_dir / "preprocessor_config.json")
    _require_fields(_PROCESSOR_DEFAULTS | processor, _PROCESSOR_DEFAULTS, "processor")
    _require_fields(processor, _PROCESSOR_REQUIRED, "processor")
    return {
        "input_image_h": IMAGE_SIZE,
        "input_image_w": IMAGE_SIZE,
        "num_classes": CLASSES,
        "labels": [labels[index] for index in ids],
        "vocabulary_id": MODEL_ID,
    }


def weight_shapes():
    shapes = {}

    def affine(name, shape, *, bias=True):
        shapes[f"{name}.weight"] = shape
        if bias:
            shapes[f"{name}.bias"] = (shape[0],)

    affine(f"{PATCH}.patch_embeddings.projection", (WIDTHS[0], 3, 4, 4))
    affine(f"{PATCH}.norm", (WIDTHS[0],))
    for stage, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
        stage_name = f"{ENCODER}.{stage}"
        for index in range(depth):
            block = f"{stage_name}.layers.{index}"
            modulation = f"{block}.modulation"
            affine(f"{block}.norm1", (width,))
            affine(f"{block}.norm2", (width,))
            affine(f"{block}.mlp.fc1", (4 * width, width))
            affine(f"{block}.mlp.fc2", (width, 4 * width))
            affine(f"{modulation}.projection_in", (2 * width + len(KERNELS) + 1, width))
            affine(f"{modulation}.projection_context", (width, width, 1, 1))
            affine(f"{modulation}.projection_out", (width, width))
            for level, kernel in enumerate(KERNELS):
                affine(
                    f"{modulation}.focal_layers.{level}.0",
                    (width, 1, kernel, kernel),
                    bias=False,
                )
        if stage + 1 < len(WIDTHS):
            next_width = WIDTHS[stage + 1]
            affine(f"{stage_name}.downsample.projection", (next_width, width, 2, 2))
            affine(f"{stage_name}.downsample.norm", (next_width,))
    affine("focalnet.layernorm", (WIDTHS[-1],))
    affine("classifier", (CLASSES, WIDTHS[-1]))
    return shapes


def load_weights(model_dir: Path):
    import torch

    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    expected = weight_shapes()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("FocalNet checkpoint tensor names do not match the Tiny classifier")
    weights = {}
    for name, shape in expected.items():
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.dtype != torch.float32
            or tuple(tensor.shape) != shape
        ):
            raise ValueError(f"Invalid FocalNet tensor shape or dtype: {name}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"FocalNet tensor has nonfinite values: {name}")
        weights[name] = tensor.detach().contiguous().numpy()
    return weights
