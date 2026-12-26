# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import Variant, family_support

_describe = family_support(
    model_types=("pe_audio",),
    architectures=("PeAudioFrameLevelModel",),
    tasks=("audio_features",),
    default_task="audio_features",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata):
    architectures = metadata.config.get("architectures", [])
    if architectures and architectures != ["PeAudioFrameLevelModel"]:
        return None
    return _describe(metadata)
