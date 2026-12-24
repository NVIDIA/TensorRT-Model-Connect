# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize the component layout of ACE-Step v1.5 XL Turbo."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_COMPONENTS = {
    "condition_encoder": ("ace_step", "AceStepConditionEncoder"),
    "scheduler": ("diffusers", "FlowMatchEulerDiscreteScheduler"),
    "text_encoder": ("transformers", "Qwen3Model"),
    "tokenizer": ("transformers", "Qwen2TokenizerFast"),
    "transformer": ("diffusers", "AceStepTransformer1DModel"),
    "vae": ("diffusers", "AutoencoderOobleck"),
}
TRANSFORMER_SHARDS = (
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
)


def transformer_shards(root):
    return tuple(root / name for name in TRANSFORMER_SHARDS)


_REQUIRED_FILES = frozenset(
    {
        "condition_encoder/config.json",
        "condition_encoder/diffusion_pytorch_model.safetensors",
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "tokenizer/tokenizer.json",
        "transformer/config.json",
        *TRANSFORMER_SHARDS,
        "transformer/diffusion_pytorch_model.safetensors.index.json",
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
    if metadata.pipeline_class != "AceStepPipeline" or not _REQUIRED_FILES.issubset(metadata.files):
        return None
    for name, (library, cls) in _COMPONENTS.items():
        component = metadata.model_index.get(name)
        if name == "condition_encoder" and component == ["diffusers", cls]:
            continue
        if component != [library, cls]:
            return None
    return _SUPPORT
