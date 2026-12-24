# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support


TASK = "audio_to_speaker_embedding"
ARCHITECTURE = "UniSpeechSatForXVector"
_describe = family_support(
    model_types=("unispeech-sat",),
    architectures=(ARCHITECTURE,),
    tasks=(TASK,),
    default_task=TASK,
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata):
    config = metadata.config
    if (
        config.get("model_type") != "unispeech-sat"
        or config.get("architectures") != [ARCHITECTURE]
        or config.get("hidden_size") != 768
        or config.get("num_hidden_layers") != 12
        or config.get("xvector_output_dim") != 512
    ):
        return None
    return _describe(metadata)
