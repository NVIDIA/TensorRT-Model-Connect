# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    architectures=("InklingForConditionalGeneration",),
    tasks=("image_audio_text_to_text",),
    default_task="image_audio_text_to_text",
    default_precision="bf16",
)
