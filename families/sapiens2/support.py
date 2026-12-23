# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import Variant, family_support

_describe = family_support(
    model_types=("sapiens2",),
    architectures=("Sapiens2ForPoseEstimation",),
    tasks=("keypoint_detection",),
    default_task="keypoint_detection",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata):
    if metadata.model_type != "sapiens2" or metadata.config.get("architectures") != [
        "Sapiens2ForPoseEstimation"
    ]:
        return None
    return _describe(metadata)
