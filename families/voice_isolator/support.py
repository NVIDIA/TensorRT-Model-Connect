# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    required_files=("denoiser.safetensors", "denoiser_realtime.safetensors"),
    tasks=("audio_to_audio",),
    default_task="audio_to_audio",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16", manifests=("voice-isolator-v1-offline-fp16",)),
        Variant(precision="fp32", manifests=("voice-isolator-v1-offline",)),
        Variant(precision="fp16", quantization="fp8", manifests=("voice-isolator-v1-offline-fp8",)),
    ),
)
