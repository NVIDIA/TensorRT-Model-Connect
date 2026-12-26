# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select the released C-RADIO ViT-H/16 checkpoint layout."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support


TASKS = (
    "image_to_token_and_pooled_features",
    "image_to_token_features",
    "image_to_pooled_features",
)
DEFAULT_TASK = TASKS[0]

_support = family_support(
    architectures=("RADIOModel",),
    tasks=TASKS,
    default_task=DEFAULT_TASK,
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata: ModelMetadata):
    args = metadata.config.get("args")
    if (
        metadata.config.get("model_type") not in (None, "")
        or metadata.architectures != ("RADIOModel",)
        or metadata.config.get("version") != "radio_v2.1"
        or not isinstance(args, dict)
        or args.get("model") != "vit_huge_patch16_224_mlpnorm"
    ):
        return None
    return _support(metadata)
