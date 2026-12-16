# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("llava_next_video",),
    architectures=("LlavaNextVideoForConditionalGeneration",),
    tasks=("video_language_generation",),
    default_task="video_language_generation",
    default_precision="fp32",
)
