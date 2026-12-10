# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if (
        metadata.model_type == "xlm"
        and metadata.architectures == ("XLMWithLMHeadModel",)
        and not metadata.config.get("causal", False)
    ):
        return FamilySupport(
            ("masked_text_to_token_scores",), "masked_text_to_token_scores", "fp32"
        )
    return None
