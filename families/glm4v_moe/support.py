# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multimodal MoE ownership, with checkpoint BF16 precision preserved."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("glm4v_moe",),
    tasks=("vision_language_generation",),
    default_task="vision_language_generation",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)
