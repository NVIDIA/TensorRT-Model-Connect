# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("granite_speech_plus",),
    architectures=("GraniteSpeechPlusForConditionalGeneration",),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="bf16",
    variants=(Variant("bf16"), Variant("bf16", "fp8"), Variant("fp32")),
)
