# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("dia",),
    architectures=("DiaForConditionalGeneration",),
    tasks=("text_to_speech", "audio_generation"),
    default_task="text_to_speech",
    default_precision="fp32",
)
