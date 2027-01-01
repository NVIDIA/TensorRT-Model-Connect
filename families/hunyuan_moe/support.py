# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact Hunyuan A13B metadata, with checkpoint precision preserved."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("hunyuan_v1_moe",),
    tasks=("text_generation",),
    default_task="text_generation",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)
