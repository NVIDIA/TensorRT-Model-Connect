# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    required_files=("denoiser.safetensors", "denoiser_realtime.safetensors"),
    tasks=("speech_to_speech",),
    default_task="speech_to_speech",
    default_precision="fp32",
    variants=(Variant(precision="fp32", manifests=("voice-isolator-v1-offline",)),),
)
