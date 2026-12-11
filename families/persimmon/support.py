# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport

SUPPORT = FamilySupport(
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)


def describe(metadata):
    if metadata.model_type == "persimmon" and metadata.architectures == ("PersimmonForCausalLM",):
        return SUPPORT
    return None
