# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type == "mobilevitv2" and metadata.architectures in (
        ("MobileViTv2ForImageClassification",),
        ("MobileViTV2ForImageClassification",),
    ):
        return FamilySupport(("image_to_class_scores",), "image_to_class_scores", "fp32")
    return None
