# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("encodec",),
    architectures=("EncodecModel",),
    tasks=("audio_to_codec_tokens", "codec_tokens_to_audio", "audio_codec"),
    default_task="audio_to_codec_tokens",
    default_precision="fp32",
)
