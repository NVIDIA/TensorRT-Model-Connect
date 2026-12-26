# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, Variant


def describe(metadata):
    if metadata.model_type == "perceiver" and metadata.architectures == ("PerceiverForMaskedLM",):
        return FamilySupport(
            ("masked_text_to_token_scores",),
            "masked_text_to_token_scores",
            "fp16",
            variants=(Variant("fp16"), Variant("fp32")),
        )
    return None
