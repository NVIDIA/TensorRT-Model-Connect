# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video-LLaVA checkpoint ownership and supported Task modes."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("video_llava",),
    architectures=("VideoLlavaForConditionalGeneration",),
    tasks=("images_text_to_text", "video_text_to_text", "image_video_text_to_text"),
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)
