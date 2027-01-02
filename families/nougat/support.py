# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize the Nougat-base composition without claiming other Donut-Swin models."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

PRECISIONS = ("fp16", "fp32")
_SUPPORT = FamilySupport(
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)


def _same_json_value(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and _matches(actual, expected)
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_json_value(left, right) for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def _matches(block: object, signature: dict) -> bool:
    return isinstance(block, dict) and all(
        key in block and _same_json_value(block[key], value) for key, value in signature.items()
    )


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if (
        metadata.model_type != "vision-encoder-decoder"
        or "VisionEncoderDecoderModel" not in metadata.architectures
    ):
        return None
    config = metadata.config
    # Donut also uses these component types. Its page grid, stage depths and
    # decoder vocabulary and depth differ from the Nougat-base graph.
    if not _matches(
        config.get("encoder"),
        {
            "model_type": "donut-swin",
            "image_size": [896, 672],
            "depths": [2, 2, 14, 2],
            "embed_dim": 128,
        },
    ):
        return None
    if not _matches(
        config.get("decoder"),
        {
            "model_type": "mbart",
            "vocab_size": 50_000,
            "d_model": 1024,
            "decoder_layers": 10,
        },
    ):
        return None
    return _SUPPORT
