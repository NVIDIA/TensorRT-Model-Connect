# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for ELF."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, family_support


_CONDITIONAL = "conditional_text_generation"
_UNCONDITIONAL = "unconditional_text_generation"
_TASKS = (_CONDITIONAL, _UNCONDITIONAL, "text_generation")
_MODEL_TYPES = ("elf", "elf_flow", "elfflow", "embedded_language_flow")
_STATIC = family_support(model_types=_MODEL_TYPES, tasks=_TASKS, default_task=_UNCONDITIONAL)
_CHECKPOINTS = tuple(
    family_support(
        required_files=(config, "checkpoint_0/_CHECKPOINT_METADATA", "checkpoint_0/manifest.ocdbt"),
        tasks=_TASKS,
        default_task=task,
    )
    for config, task in (
        ("ELF-B-de-en.yml", _CONDITIONAL),
        ("ELF-B-xsum.yml", _CONDITIONAL),
        ("ELF-B-owt.yml", _UNCONDITIONAL),
    )
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    for match in _CHECKPOINTS:
        support = match(metadata)
        if support is not None:
            return support
    support = _STATIC(metadata)
    if support is None:
        return None
    value = metadata.config.get("max_input_length") or metadata.config.get("elf_max_input_length") or 0
    try:
        source_length = int(value)
    except (TypeError, ValueError, OverflowError):
        return support
    if source_length > 0:
        return FamilySupport(tasks=_TASKS, default_task=_CONDITIONAL)
    return support
