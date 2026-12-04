# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint identity and Task support for LASR CTC."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_SUPPORT = FamilySupport(
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="fp32",
    variants=(
        Variant(precision="fp32"),
        Variant(precision="bf16"),
    ),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Match LASR CTC checkpoints using the same identity rules as config.resolve."""
    if metadata.model_type.strip().lower() != "lasr_ctc":
        return None
    if metadata.architectures and metadata.architectures != ("LasrForCTC",):
        return None
    return _SUPPORT
