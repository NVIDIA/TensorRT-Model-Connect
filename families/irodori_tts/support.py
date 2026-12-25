# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support declaration for Irodori-TTS v5 Small."""

from tensorrt_model_connect.model_support import (
    FamilySupport,
    ModelMetadata,
    Variant,
    family_support,
)

CHECKPOINT_REPO_ID = "Aratako/Irodori-TTS-v5-Small"
CHECKPOINT_COMMIT_SHA = "4d96f8a7c51ae62c70b89ee34b735e521eb074c6"
CODEC_REPO_ID = "Aratako/Semantic-DACVAE-Japanese-32dim"
CODEC_COMMIT_SHA = "47376ee24834d7a05a48ebabfe3cde29b3c5e214"
CODEC_WEIGHTS_FILE = "weights.pth"

REQUIRED_SNAPSHOT_FILES = (
    "model.safetensors",
    "architecture.svg",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)
DISALLOWED_V4_FILES = ("EMOJI_ANNOTATIONS.md",)

_SUPPORT = FamilySupport(
    tasks=("text_to_speech",),
    default_task="text_to_speech",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)

_identity = family_support(
    model_types=("irodori_tts",),
    architectures=("TextToLatentRFDiT",),
    tasks=("text_to_speech",),
    default_task="text_to_speech",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Match explicit Irodori-TTS metadata or the v5-Small snapshot file layout.

    The published ``Aratako/Irodori-TTS-v5-Small`` snapshot stores its model and
    ModernBERT backbone configs in ``model.safetensors`` metadata rather than a
    top-level ``config.json``, alongside ``architecture.svg`` and a ``tokenizer/``
    subdirectory (unlike v4.1 Small, which ships ``EMOJI_ANNOTATIONS.md`` and
    no ``architecture.svg``).
    """
    matched = _identity(metadata)
    if matched is not None:
        return matched
    files = set(metadata.files)
    if (
        not metadata.config
        and not metadata.model_index
        and set(REQUIRED_SNAPSHOT_FILES).issubset(files)
        and not any(marker in files for marker in DISALLOWED_V4_FILES)
    ):
        return _SUPPORT
    return None
