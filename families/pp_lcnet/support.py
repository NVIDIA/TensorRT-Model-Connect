# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support declaration for the four-class PP-LCNet document orientation head."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

LABELS = ("0", "90", "180", "270")
STAGES = (
    ((3, 16, 32, 1, False),),
    ((3, 32, 64, 2, False), (3, 64, 64, 1, False)),
    ((3, 64, 128, 2, False), (3, 128, 128, 1, False)),
    ((3, 128, 256, 2, False),) + ((5, 256, 256, 1, False),) * 5,
    ((5, 256, 512, 2, True), (5, 512, 512, 1, True)),
)
_DEFAULTS = {
    "scale": 1.0,
    "reduction": 4,
    "hidden_dropout_prob": 0.2,
    "class_expand": 1280,
    "hidden_act": "hardswish",
    "stem_channels": 16,
    "stem_stride": 2,
    "divisor": 8,
    "num_channels": 3,
    "num_labels": 4,
    "quantization_config": None,
}


def is_orientation_config(metadata: ModelMetadata) -> bool:
    if metadata.model_type != "pp_lcnet":
        return False
    config = metadata.config
    labels = {str(index): label for index, label in enumerate(LABELS)}
    if config.get("id2label") != labels:
        return False
    inverse = {label: index for index, label in enumerate(LABELS)}
    if not _same_value(config.get("label2id", inverse), inverse):
        return False
    architecture = "PPLCNetForImageClassification"
    if config.get("architectures", [architecture]) != [architecture]:
        return False
    if config.get("architecture", architecture) != architecture:
        return False
    blocks = config.get("block_configs")
    default_blocks = [[list(block) for block in stage] for stage in STAGES]
    if blocks is not None and not _same_value(blocks, default_blocks):
        return False
    return all(
        _same_value(config.get(key, expected), expected) for key, expected in _DEFAULTS.items()
    )


def _same_value(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same_value(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same_value(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if type(expected) is float:
        return type(actual) in (int, float) and actual == expected
    return type(actual) is type(expected) and actual == expected


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if not is_orientation_config(metadata):
        return None
    return FamilySupport(
        tasks=("image_to_class_scores",),
        default_task="image_to_class_scores",
        variants=(Variant("fp32"),),
    )
