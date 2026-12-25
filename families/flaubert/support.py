# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify the FlauBERT masked language modeling head."""

from tensorrt_model_connect.model_support import Variant, family_support

_TASK = "masked_text_to_token_scores"
_ARCHITECTURE = "FlaubertWithLMHeadModel"
_describe_head = family_support(
    architectures=(_ARCHITECTURE,),
    tasks=(_TASK,),
    default_task=_TASK,
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata):
    if metadata.model_type != "flaubert" or metadata.architectures != (_ARCHITECTURE,):
        return None
    return _describe_head(metadata)
