# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    architectures=("KyutaiSpeechToTextForConditionalGeneration",),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="bf16", quantization="fp8"),
        Variant(precision="fp32"),
    ),
)
