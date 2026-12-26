# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cohere2 MoE model identity and task."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("cohere2_moe",),
    architectures=("Cohere2MoeForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp32"),
    ),
)
