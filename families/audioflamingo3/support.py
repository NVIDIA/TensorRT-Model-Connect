# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for Audio Flamingo 3."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("audioflamingo3",),
    architectures=("AudioFlamingo3ForConditionalGeneration",),
    tasks=("audio_text_to_text",),
    default_task="audio_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="fp32"), Variant(precision="bf16", quantization="fp8")),
)
