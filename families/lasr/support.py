# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint identity and Task support for LASR CTC."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("lasr_ctc",),
    architectures=("LasrForCTC",),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="fp32",
    variants=(
        Variant(precision="fp32"),
        Variant(precision="bf16"),
    ),
)
