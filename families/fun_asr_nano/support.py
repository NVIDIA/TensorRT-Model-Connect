# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import (
    FamilySupport,
    ModelMetadata,
    Variant,
    family_support,
)

_describe = family_support(
    model_types=("fun_asr_nano",),
    architectures=("FunAsrNanoForConditionalGeneration",),
    tasks=("transcription",),
    default_task="transcription",
    default_precision="bf16",
    variants=(Variant("bf16"), Variant("bf16", "fp8"), Variant("fp32")),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type != "fun_asr_nano":
        return None
    return _describe(metadata)
