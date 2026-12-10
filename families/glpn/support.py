# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type == "glpn" and metadata.architectures == ("GLPNForDepthEstimation",):
        return FamilySupport(
            tasks=("image_to_spatial_features",),
            default_task="image_to_spatial_features",
            default_precision="fp32",
        )
    return None
