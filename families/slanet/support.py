# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type == "slanet" and metadata.architectures in (
        (),
        ("SLANetForTableRecognition",),
    ):
        return FamilySupport(("image_to_spatial_features",), "image_to_spatial_features", "fp32")
    return None
