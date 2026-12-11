# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support policy for the HunyuanVideo 1.5 text-to-video pipeline."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    pipeline_classes=("HunyuanVideo15Pipeline",),
    tasks=("text_to_video",),
    default_task="text_to_video",
    default_precision="bf16",
)
