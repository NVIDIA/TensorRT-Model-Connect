# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch and validate the published text detector configuration."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

# These topology and processor fields identify the published Tiny Det export.
MODEL = {
    "model_type": "pp_ocrv6_small_det",
    "reduction": 4,
    "layer_list_out_channels": [32, 48, 64, 160],
    "neck_out_channels": 64,
    "kernel_list": [3, 2, 2],
    "interpolate_mode": "nearest",
    "dilated_kernel_size": 5,
}

BACKBONE = {
    "model_type": "pp_lcnet_v4",
    "stem_channels": [3, 16, 32],
    "stem_type": "large",
    "out_features": ["stage1", "stage2", "stage3", "stage4"],
    "out_indices": [1, 2, 3, 4],
    "block_configs": [
        [[3, 32, 32, 1, True], [3, 32, 32, 1, False]],
        [[3, 32, 48, 2, False], [3, 48, 48, 1, True], [3, 48, 48, 1, False]],
        [
            [3, 48, 64, 2, False],
            [3, 64, 64, 1, True],
            [3, 64, 64, 1, False],
            [3, 64, 64, 1, True],
            [3, 64, 64, 1, False],
        ],
        [[3, 64, 160, 2, False], [3, 160, 160, 1, True], [3, 160, 160, 1, False]],
    ],
}

PROCESSOR = {
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_processor_type": "PPOCRV5ServerDetImageProcessor",
    "limit_side_len": 736,
    "limit_type": "min",
    "max_side_limit": 4000,
    "image_mean": [0.406, 0.456, 0.485],
    "image_std": [0.225, 0.224, 0.229],
    "rescale_factor": 0.00392156862745098,
    "resample": 2,
}

_BACKBONE_DEFAULTS = {
    "hidden_act": "relu",
    "num_channels": 3,
    "reduction": 4,
    "scale": 1.0,
    "stem_strides": [2, 1, 1, 2, 1],
    "use_learnable_affine_block": False,
}


def _matches(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _matches(value[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(actual, required) for actual, required in zip(value, expected, strict=True)
        )
    return value == expected


def _has_fields(raw, expected):
    return isinstance(raw, dict) and all(
        _matches(raw.get(key), value) for key, value in expected.items()
    )


def validate_model(raw: dict) -> None:
    if not _has_fields(raw, MODEL):
        raise ValueError("pp_ocrv6_small_det requires the published text detector topology")
    backbone = raw.get("backbone_config")
    if (
        not _has_fields(backbone, BACKBONE)
        or any(
            not _matches(backbone.get(key, value), value)
            for key, value in _BACKBONE_DEFAULTS.items()
        )
        or raw.get("id2label", {"0": "text"}) != {"0": "text"}
        or raw.get("architectures", ["PPOCRV6SmallDetForObjectDetection"])
        != ["PPOCRV6SmallDetForObjectDetection"]
        or raw.get("quantization_config") is not None
    ):
        raise ValueError("pp_ocrv6_small_det requires the published PP-LCNetV4 text detector")


def validate_processor(raw: dict) -> None:
    if not _has_fields(raw, PROCESSOR):
        raise ValueError("pp_ocrv6_small_det requires the published text detector processor")


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    try:
        validate_model(metadata.config)
    except ValueError:
        return None
    return FamilySupport(
        tasks=("image_to_boxes",),
        default_task="image_to_boxes",
        variants=(Variant("fp32"),),
    )
