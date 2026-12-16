# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for GLM-ASR."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("glmasr", "glm_asr"),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
)
