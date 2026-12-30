# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, Variant


def describe(metadata):
    if metadata.model_type == "mlcd" and metadata.architectures == ("MLCDVisionModel",):
        return FamilySupport(
            ("image_to_pooled_features",),
            "image_to_pooled_features",
            "fp16",
            variants=(
                Variant(precision="fp16"),
                Variant(precision="fp32"),
                Variant(precision="fp16", quantization="fp8"),
            ),
        )
    return None
