# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for deepseek_v2."""

from tensorrt_model_connect.model_support import family_support


_describe_deepseek = family_support(
    model_types=("deepseek_v2", "deepseek_v3", "deepseekv2"),
    tasks=("text_generation",),
    default_task="text_generation",
)

_describe_glm = family_support(
    model_types=("glm4_moe_lite",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)


def describe(metadata):
    return _describe_glm(metadata) or _describe_deepseek(metadata)
