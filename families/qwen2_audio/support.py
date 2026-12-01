# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint ownership and native task."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("qwen2_audio",),
    architectures=("Qwen2AudioForConditionalGeneration",),
    tasks=("audio_text_to_text",),
    default_task="audio_text_to_text",
    default_precision="bf16",
)
