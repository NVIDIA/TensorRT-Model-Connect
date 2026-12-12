# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport

TASK = "images_to_keypoint_matches"


def describe(metadata):
    if metadata.model_type == "efficientloftr" and metadata.architectures == (
        "EfficientLoFTRForKeypointMatching",
    ):
        return FamilySupport((TASK,), TASK, "fp32")
    return None
