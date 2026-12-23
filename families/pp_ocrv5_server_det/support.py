# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch and validate the published text detector configuration."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

MODEL = {
    "model_type": "pp_ocrv5_server_det",
    "mode": "large",
    "upsample_mode": "nearest",
    "upsample_align_mode": 1,
    "use_lab": False,
    "use_last_conv": True,
    "class_expand": 2048,
    "class_num": 1000,
    "out_indices": [0, 1, 2, 3],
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
    "head_in_channels": 1024,
    "scale_factor": 2,
    "scale_factor_list": [1, 2, 4, 8],
    "hidden_act": "relu",
    "kernel_list": [3, 2, 2],
}

BACKBONE = {
    "model_type": "hgnet_v2",
    "arch": "L",
    "return_idx": [0, 1, 2, 3],
    "freeze_stem_only": True,
    "freeze_at": 0,
    "freeze_norm": True,
    "lr_mult_list": [0, 0.05, 0.05, 0.05, 0.05],
    "out_features": ["stage1", "stage2", "stage3", "stage4"],
}

PROCESSOR = {
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_processor_type": "PPOCRV5ServerDetImageProcessor",
    "limit_side_len": 960,
    "limit_type": "max",
    "max_side_limit": 4000,
    "image_mean": [0.406, 0.456, 0.485],
    "image_std": [0.225, 0.224, 0.229],
    "rescale_factor": 0.00392156862745098,
    "resample": 2,
}

# The Hub preprocessor also carries these descriptive or legacy Paddle fields.
_PROCESSOR_METADATA = {"_valid_processor_keys", "model_input_names", "keep_keys"}
_PROCESSOR_DEFAULTS = {
    "do_convert_rgb": True,
    "image_mode": "BGR",
    "channel_first": False,
    "normalize_order": "hwc",
    "do_to_chw": True,
}

_BACKBONE_DEFAULTS = {
    "num_channels": 3,
    "hidden_act": "relu",
    "stem_channels": [3, 32, 48],
    "stem_strides": [2, 1, 1, 2, 1],
    "stage_in_channels": [48, 128, 512, 1024],
    "stage_mid_channels": [48, 96, 192, 384],
    "stage_out_channels": [128, 512, 1024, 2048],
    "stage_num_blocks": [1, 1, 3, 1],
    "stage_downsample": [False, True, True, True],
    "stage_downsample_strides": [2, 2, 2, 2],
    "stage_light_block": [False, False, True, True],
    "stage_kernel_size": [3, 3, 5, 5],
    "stage_numb_of_layers": [6, 6, 6, 6],
    "use_learnable_affine_block": False,
}


HGNET_STAGES = (
    (48, 48, 128, 1, 3),
    (128, 96, 512, 1, 3),
    (512, 192, 1024, 3, 5),
    (1024, 384, 2048, 1, 5),
)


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
        raise ValueError("pp_ocrv5_server_det requires the published text detector topology")
    backbone = raw.get("backbone_config")
    if (
        not _has_fields(backbone, BACKBONE)
        or any(
            not _matches(backbone.get(key, value), value)
            for key, value in _BACKBONE_DEFAULTS.items()
        )
        or raw.get("interpolate_mode", "nearest") != "nearest"
        or raw.get("id2label", {"0": "text"}) != {"0": "text"}
        or raw.get("architectures", ["PPOCRV5ServerDetForObjectDetection"])
        != ["PPOCRV5ServerDetForObjectDetection"]
        or raw.get("quantization_config") is not None
    ):
        raise ValueError("pp_ocrv5_server_det requires the published HGNetV2 text detector")


def validate_processor(raw: dict) -> None:
    if (
        not _has_fields(raw, PROCESSOR)
        or raw.keys() - PROCESSOR.keys() - _PROCESSOR_DEFAULTS.keys() - _PROCESSOR_METADATA
        or any(
            not _matches(raw.get(key, value), value) for key, value in _PROCESSOR_DEFAULTS.items()
        )
    ):
        raise ValueError("pp_ocrv5_server_det requires the published text detector processor")


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    try:
        validate_model(metadata.config)
    except ValueError:
        return None
    return FamilySupport(
        tasks=("image_to_boxes",),
        default_task="image_to_boxes",
        default_precision="fp16",
        variants=(Variant("fp16"), Variant("fp32")),
    )
