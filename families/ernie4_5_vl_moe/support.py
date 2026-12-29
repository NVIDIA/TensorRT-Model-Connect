# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model and task ownership for the original ERNIE 4.5 VL checkpoint."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("ernie4_5_moe_vl",),
    architectures=("Ernie4_5_VLMoeForConditionalGeneration",),
    tasks=("images_text_to_text", "video_text_to_text"),
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)
