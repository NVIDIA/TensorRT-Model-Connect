# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

_describe_head = family_support(
    architectures=("XLMWithLMHeadModel",),
    tasks=("masked_text_to_token_scores",),
    default_task="masked_text_to_token_scores",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata):
    if metadata.model_type != "xlm" or metadata.config.get("causal", False):
        return None
    return _describe_head(metadata)
