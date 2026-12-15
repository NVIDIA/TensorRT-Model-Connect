# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Voxtral Realtime owns the complete-recording speech transcription task."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("voxtral_realtime",),
    architectures=("VoxtralRealtimeForConditionalGeneration",),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="bf16",
)
