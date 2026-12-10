# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership of the Latin PP-OCRv5 mobile recognizer topology."""

from tensorrt_model_connect.model_support import FamilySupport

HEIGHT = 48
PAD_WIDTH = 320
MAX_WIDTH = 3200
CLASSES = 838
FEATURES = 480

BLOCKS = [
    [[3, 16, 32, 1, False]],
    [[3, 32, 64, 1, False], [3, 64, 64, 1, False]],
    [[3, 64, 128, [2, 1], False], [3, 128, 128, 1, False]],
    [[3, 128, 256, [1, 2], False]] + [[5, 256, 256, 1, False]] * 4,
    [
        [5, 256, 512, [2, 1], True],
        [5, 512, 512, 1, True],
        [5, 512, 512, [2, 1], False],
        [5, 512, 512, 1, False],
    ],
]

_MODEL = {
    "model_type": "pp_ocrv5_mobile_rec",
    "hidden_act": "silu",
    "hidden_size": 120,
    "mlp_ratio": 2.0,
    "depth": 2,
    "head_out_channels": CLASSES,
    "conv_kernel_size": [1, 3],
    "qkv_bias": True,
    "num_attention_heads": 8,
    "attention_dropout": 0.0,
}
_BACKBONE = {
    "model_type": "pp_lcnet_v3",
    "scale": 0.95,
    "divisor": 16,
    "block_configs": BLOCKS,
    "out_features": ["stage2", "stage3", "stage4", "stage5"],
    "out_indices": [2, 3, 4, 5],
}
_SUPPORT = FamilySupport(
    tasks=("images_text_to_text", "image_to_token_features"),
    default_task="images_text_to_text",
    default_precision="fp32",
)


def _same_value(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same_value(item, reference) for item, reference in zip(value, expected, strict=True)
        )
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and _matches(value, expected)
    return value == expected


def _matches(config, expected):
    return isinstance(config, dict) and all(
        _same_value(config.get(key), value) for key, value in expected.items()
    )


def describe(metadata):
    config = metadata.config
    if not _matches(config, _MODEL):
        return None
    if config.get("quantization_config") is not None or not _same_value(
        config.get("layer_norm_eps", 1e-6), 1e-6
    ):
        return None
    if any(arch != "PPOCRV5MobileRecForTextRecognition" for arch in metadata.architectures):
        return None
    backbone = config.get("backbone_config")
    if not _matches(backbone, _BACKBONE):
        return None
    defaults = {
        "stem_channels": 16,
        "stem_stride": 2,
        "reduction": 4,
        "conv_symmetric_num": 4,
        "hidden_act": "hardswish",
    }
    if any(not _same_value(backbone.get(key, value), value) for key, value in defaults.items()):
        return None
    return _SUPPORT


def validate_processor(config):
    required = {
        "model_type": "pp_ocrv5_mobile_rec",
        "do_convert_rgb": True,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_pad": True,
        "max_image_width": MAX_WIDTH,
        "size": {"height": HEIGHT, "width": PAD_WIDTH},
        "pad_size": {"height": HEIGHT, "width": PAD_WIDTH},
    }
    if not _matches(config, required):
        raise ValueError("unsupported PP-OCRv5 mobile processor")
    defaults = {
        "resample": 2,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "rescale_factor": 1.0 / 255,
        "do_center_crop": False,
    }
    if any(not _same_value(config.get(key, value), value) for key, value in defaults.items()):
        raise ValueError("unsupported PP-OCRv5 mobile processor normalization or resize")
    characters = config.get("character_list")
    if (
        not isinstance(characters, list)
        or len(characters) != CLASSES
        or characters[0] != "blank"
        or any(not isinstance(char, str) or not char for char in characters)
    ):
        raise ValueError("invalid PP-OCRv5 mobile CTC vocabulary")
    return characters
