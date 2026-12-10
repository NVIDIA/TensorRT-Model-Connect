# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for the published PP-OCRv6 tiny recognition topology."""

from tensorrt_model_connect.model_support import FamilySupport, Variant

HEIGHT = 48
MIN_WIDTH = 320
MAX_WIDTH = 3200
VOCAB_SIZE = 6906

STAGES = [
    [[3, 48, 48, 1, True]],
    [[3, 48, 48, 1, False]],
    [[3, 48, 96, [2, 1], False], [3, 96, 96, 1, True], [3, 96, 96, 1, False]],
    [
        [3, 96, 160, [2, 1], False],
        [3, 160, 160, 1, True],
        [3, 160, 160, 1, False],
        [3, 160, 160, 1, False],
    ],
]
MODEL = {
    "model_type": "pp_ocrv6_tiny_rec",
    "hidden_size": 80,
    "head_out_channels": VOCAB_SIZE,
    "backbone_config": {
        "model_type": "pp_lcnet_v4",
        "stem_type": "small",
        "stem_channels": [3, 24, 48],
        "out_features": ["stage1", "stage2", "stage3", "stage4"],
        "out_indices": [1, 2, 3, 4],
        "block_configs": STAGES,
    },
}
_PROCESSOR = {
    "size": {"height": HEIGHT, "width": MIN_WIDTH},
    "pad_size": {"height": HEIGHT, "width": MIN_WIDTH},
    "max_image_width": MAX_WIDTH,
    "do_resize": True,
    "do_convert_rgb": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_pad": True,
    "do_center_crop": False,
    "resample": 2,
    "rescale_factor": 1.0 / 255,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def _exact(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _exact(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _exact(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def validate_model(config):
    if not isinstance(config, dict):
        raise ValueError("PP-OCRv6 tiny recognition expects a configuration object")
    for key in ("model_type", "hidden_size", "head_out_channels"):
        if not _exact(config.get(key), MODEL[key]):
            raise ValueError(f"unsupported PP-OCRv6 tiny recognition {key}")
    backbone = config.get("backbone_config")
    if not isinstance(backbone, dict):
        raise ValueError("PP-OCRv6 tiny recognition requires PP-LCNetV4")
    for key, expected in MODEL["backbone_config"].items():
        if not _exact(backbone.get(key), expected):
            raise ValueError(f"unsupported PP-LCNetV4 {key}")
    if not all(
        _exact(backbone.get(key, expected), expected)
        for key, expected in {
            "reduction": 4,
            "scale": 1.0,
            "num_channels": 3,
            "use_learnable_affine_block": False,
        }.items()
    ):
        raise ValueError("unsupported PP-LCNetV4 channel configuration")
    if config.get("quantization_config") is not None:
        raise ValueError("PP-OCRv6 tiny recognition requires unquantized weights")


def validate_processor(config):
    if not isinstance(config, dict):
        raise ValueError("PP-OCRv6 tiny recognition expects a processor object")
    for key, expected in _PROCESSOR.items():
        if not _exact(config.get(key, expected), expected):
            raise ValueError(f"unsupported PP-OCRv6 tiny recognition processor {key}")
    characters = config.get("character_list")
    if (
        not isinstance(characters, list)
        or len(characters) != VOCAB_SIZE
        or characters[0] != "blank"
        or any(not isinstance(value, str) or not value or "\0" in value for value in characters)
    ):
        raise ValueError("PP-OCRv6 tiny recognition requires a complete CTC character list")
    return characters


def describe(metadata):
    try:
        validate_model(metadata.config)
    except ValueError:
        return None
    return FamilySupport(
        tasks=("images_text_to_text",),
        default_task="images_text_to_text",
        variants=(Variant("fp32"),),
    )
