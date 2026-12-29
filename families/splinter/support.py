# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, Variant


def describe(metadata):
    if (
        metadata.model_type == "splinter"
        and metadata.architectures == ("SplinterForQuestionAnswering",)
        and not metadata.config.get("is_decoder", False)
    ):
        return FamilySupport(
            ("text_to_token_features",),
            "text_to_token_features",
            "fp16",
            variants=(
                Variant(precision="fp16"),
                Variant(precision="fp32"),
                Variant(precision="fp16", quantization="fp8"),
            ),
        )
    return None
