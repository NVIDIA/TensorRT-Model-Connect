# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned discovery for Qwen4-MoE multimodal checkpoints."""

from tensorrt_model_connect.model_support import Variant, family_support

TASKS = ("images_text_to_text", "video_text_to_text", "text_continuation")

describe = family_support(
    model_types=("qwen4_moe",),
    architectures=("Qwen4MoeForConditionalGeneration",),
    tasks=TASKS,
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)
