# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type == "imagegpt" and metadata.architectures in (
        (),
        ("ImageGPTForCausalImageModeling",),
    ):
        return FamilySupport(("image_to_token_features",), "image_to_token_features", "fp32")
    return None
