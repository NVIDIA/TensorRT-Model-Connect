# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and Task declarations for BridgeTower."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_MODEL_TYPES = frozenset({"bridgetower"})
_ARCHITECTURES = frozenset(
    {
        "BridgeTowerModel",
        "BridgeTowerForContrastiveLearning",
        "BridgeTowerForImageAndTextRetrieval",
        "BridgeTowerForMaskedLM",
    }
)
_TASKS = (
    "image_text_to_embedding",
    "image_to_embedding",
    "text_to_embedding",
    "text_image_to_relevance",
)
_SUPPORT = FamilySupport(
    tasks=_TASKS,
    default_task="text_image_to_relevance",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def _subconfig_has_architecture(config: dict, key: str, expected: str) -> bool:
    sub = config.get(key)
    if not isinstance(sub, dict):
        return False
    archs = sub.get("architectures")
    if isinstance(archs, str):
        return archs == expected
    if isinstance(archs, list):
        return any(isinstance(item, str) and item == expected for item in archs)
    return False


def describe(metadata: ModelMetadata):
    if metadata.model_type.lower() in _MODEL_TYPES:
        return _SUPPORT
    if any(arch in _ARCHITECTURES for arch in metadata.architectures):
        return _SUPPORT
    # Official BridgeTower checkpoints omit top-level model_type and architectures and
    # identify themselves through the paired vision_config and text_config blocks.
    if (
        not metadata.model_type
        and not metadata.architectures
        and _subconfig_has_architecture(metadata.config, "text_config", "BridgeTowerTextModel")
        and _subconfig_has_architecture(metadata.config, "vision_config", "BridgeTowerVisionModel")
    ):
        return _SUPPORT
    return None
