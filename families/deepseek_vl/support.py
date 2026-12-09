# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-VL checkpoint discovery."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("deepseek_vl",),
    architectures=("DeepseekVLForConditionalGeneration",),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp16",
)
