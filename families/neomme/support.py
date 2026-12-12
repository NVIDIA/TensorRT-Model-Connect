# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for NeoMME."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant, family_support

_SUPPORTED_ARCHITECTURES = frozenset({"NeoMMEModel", "NeoMMEForMaskedLM"})

_ENCODER_WITH_MLM = family_support(
    model_types=("neomme",),
    architectures=("NeoMMEModel",),
    tasks=(
        "image_to_token_features",
        "text_to_token_features",
        "masked_text_to_token_scores",
    ),
    default_task="image_to_token_features",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp16"),
        Variant(precision="fp32"),
    ),
)

_ENCODER_ONLY = FamilySupport(
    tasks=("image_to_token_features", "text_to_token_features"),
    default_task="image_to_token_features",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp16"),
        Variant(precision="fp32"),
    ),
)

_MASKED_LM = FamilySupport(
    tasks=(
        "masked_text_to_token_scores",
        "image_to_token_features",
        "text_to_token_features",
    ),
    default_task="masked_text_to_token_scores",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp16"),
        Variant(precision="fp32"),
    ),
)


def describe(metadata: ModelMetadata):
    if metadata.pipeline_class:
        return None
    if metadata.model_type and metadata.model_type != "neomme":
        return None
    if metadata.architectures and any(
        arch not in _SUPPORTED_ARCHITECTURES for arch in metadata.architectures
    ):
        return None
    if metadata.model_type != "neomme" and not metadata.architectures:
        return None
    if "NeoMMEForMaskedLM" in metadata.architectures:
        return _MASKED_LM
    if metadata.config.get("tie_word_embeddings") is False:
        return _ENCODER_ONLY
    return _ENCODER_WITH_MLM(metadata)
