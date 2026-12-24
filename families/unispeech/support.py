# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support


_describe = family_support(
    model_types=("unispeech",),
    architectures=("UniSpeechForPreTraining",),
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
    if (
        metadata.config.get("model_type") != "unispeech"
        or metadata.config.get("architectures") != ["UniSpeechForPreTraining"]
        or metadata.config.get("hidden_size") != 1024
        or metadata.config.get("num_hidden_layers") != 24
    ):
        return None
    return _describe(metadata)
