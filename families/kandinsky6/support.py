# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for Kandinsky 6 TI2VA."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    pipeline_classes=("Kandinsky6TI2VAPipeline",),
    tasks=("text_to_audio_video", "initial_image_text_to_audio_video"),
    default_task="text_to_audio_video",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)
