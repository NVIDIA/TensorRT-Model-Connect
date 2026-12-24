# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for Cohere Transcribe 2.0."""

from tensorrt_model_connect.model_support import Variant, family_support

_ARCHITECTURE = "CohereAsrV2ForConditionalGeneration"

_transcription = family_support(
    model_types=("cohere_asr_v2",),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)


def describe(metadata):
    """Claim Cohere ASR v2 checkpoints with encoder and decoder sub-configs."""
    architectures = metadata.architectures
    if architectures and _ARCHITECTURE not in architectures:
        return None
    config = metadata.config
    if not isinstance(config.get("encoder_config"), dict) or not isinstance(
        config.get("decoder_config"), dict
    ):
        return None
    return _transcription(metadata)
