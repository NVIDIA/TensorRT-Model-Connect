# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize the multi-component checkpoint layout of ACE-Step 1.5."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_REQUIRED_FILES = frozenset(
    {
        "config.json",
        "Qwen3-Embedding-0.6B/config.json",
        "Qwen3-Embedding-0.6B/model.safetensors",
        "Qwen3-Embedding-0.6B/tokenizer.json",
        "acestep-v15-turbo/config.json",
        "acestep-v15-turbo/model.safetensors",
        "acestep-v15-turbo/silence_latent.pt",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    }
)
_SUPPORT = FamilySupport(
    tasks=("text_to_audio",),
    default_task="text_to_audio",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if (
        metadata.pipeline_class
        or metadata.model_type != "acestep"
        or "AceStepConditionGenerationModel" not in metadata.architectures
        or metadata.config.get("is_turbo") is not True
        or metadata.config.get("model_version") != "turbo"
        or not _REQUIRED_FILES.issubset(metadata.files)
    ):
        return None
    return _SUPPORT
