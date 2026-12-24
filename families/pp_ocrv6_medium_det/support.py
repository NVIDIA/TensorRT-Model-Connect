# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch and validate the published text detector configuration."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

MODEL = {
    "model_type": "pp_ocrv6_medium_det",
    "upsample_mode": "nearest",
    "neck_out_channels": 256,
    "reduce_factor": 2,
    "intraclass_block_number": 4,
    "intraclass_block_config": {
        "reduce_channel": [1, 1, 0],
        "return_channel": [1, 1, 0],
        "vertical_long_to_small_conv_longratio": [[7, 1], [1, 1], [3, 0]],
        "vertical_long_to_small_conv_midratio": [[5, 1], [1, 1], [2, 0]],
        "vertical_long_to_small_conv_shortratio": [[3, 1], [1, 1], [1, 0]],
        "horizontal_small_to_long_conv_longratio": [[1, 7], [1, 1], [0, 3]],
        "horizontal_small_to_long_conv_midratio": [[1, 5], [1, 1], [0, 2]],
        "horizontal_small_to_long_conv_shortratio": [[1, 3], [1, 1], [0, 1]],
        "symmetric_conv_long_longratio": [[7, 7], [1, 1], [3, 3]],
        "symmetric_conv_long_midratio": [[5, 5], [1, 1], [2, 2]],
        "symmetric_conv_long_shortratio": [[3, 3], [1, 1], [1, 1]],
    },
    "scale_factor_list": [1, 2, 4, 8],
    "hidden_act": "relu",
    "kernel_list": [3, 2, 2],
}

BACKBONE = {
    "model_type": "pp_lcnet_v4",
    "stem_channels": [3, 64, 128],
    "stem_type": "large",
    "out_features": ["stage1", "stage2", "stage3", "stage4"],
    "out_indices": [1, 2, 3, 4],
    "block_configs": [
        [[3, 128, 128, 1, True], [3, 128, 128, 1, False]],
        [[3, 128, 256, 2, False], [3, 256, 256, 1, True], [3, 256, 256, 1, False]],
        [
            [3, 256, 512, 2, False],
            [3, 512, 512, 1, True],
            [3, 512, 512, 1, False],
            [3, 512, 512, 1, True],
            [3, 512, 512, 1, False],
        ],
        [[3, 512, 896, 2, False], [3, 896, 896, 1, True], [3, 896, 896, 1, False]],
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
        raise ValueError("pp_ocrv6_medium_det requires the published text detector topology")
    backbone = raw.get("backbone_config")
    if (
        not _has_fields(backbone, BACKBONE)
        or any(
            not _matches(backbone.get(key, value), value)
            for key, value in _BACKBONE_DEFAULTS.items()
        )
        or raw.get("interpolate_mode", "nearest") != "nearest"
        or raw.get("id2label", {"0": "text"}) != {"0": "text"}
        or raw.get("architectures", ["PPOCRV6MediumDetForObjectDetection"])
        != ["PPOCRV6MediumDetForObjectDetection"]
        or raw.get("quantization_config") is not None
    ):
        raise ValueError("pp_ocrv6_medium_det requires the published PP-LCNetV4 text detector")


def validate_processor(raw: dict) -> None:
    if not _has_fields(raw, PROCESSOR):
        raise ValueError("pp_ocrv6_medium_det requires the published text detector processor")


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    try:
        validate_model(metadata.config)
    except ValueError:
        return None
    return FamilySupport(
        tasks=("image_to_boxes",),
        default_task="image_to_boxes",
        default_precision="fp16",
        variants=(Variant("fp16"), Variant("fp32"), Variant("fp16", "fp8")),
    )
