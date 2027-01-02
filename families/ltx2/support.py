# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact ownership of the joint LTX-2 pipeline."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    pipeline_classes=("LTX2Pipeline",),
    tasks=("text_to_audio_video",),
    default_task="text_to_audio_video",
    default_precision="bf16",
)
