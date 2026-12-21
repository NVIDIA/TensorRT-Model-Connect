# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint and task support for RoFormer masked language modeling."""

from tensorrt_model_connect.model_support import Variant, family_support

_TASK = "masked_text_to_token_scores"
_ARCHITECTURE = "RoFormerForMaskedLM"

_describe_head = family_support(
    architectures=(_ARCHITECTURE,),
    tasks=(_TASK,),
    default_task=_TASK,
    default_precision="fp32",
    variants=(
        Variant(precision="fp32"),
        Variant(precision="fp16"),
        Variant(precision="bf16"),
        Variant(precision="fp32", quantization="fp8"),
    ),
)


def describe(metadata):
    raw_arch = metadata.config.get("architectures")
    if not isinstance(raw_arch, list) or raw_arch != [_ARCHITECTURE]:
        return None
    if metadata.model_type != "roformer" or metadata.architectures != (_ARCHITECTURE,):
        return None
    if metadata.config.get("is_decoder", False) is not False:
        return None
    if metadata.config.get("add_cross_attention", False) is not False:
        return None
    return _describe_head(metadata)
