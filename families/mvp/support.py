# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type == "mvp" and metadata.architectures in (
        (),
        ("MvpModel",),
        ("MvpForConditionalGeneration",),
    ):
        return FamilySupport(("text_to_token_features",), "text_to_token_features", "fp32")
    return None
