# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, Variant

_VARIANTS = (Variant(precision="fp16"), Variant(precision="fp32"))


def describe(metadata):
    if metadata.model_type == "tipsv2_dpt" and metadata.architectures == ("TIPSv2DPTModel",):
        return FamilySupport(
            ("image_to_spatial_features",), "image_to_spatial_features", "fp16", _VARIANTS
        )
    return None
