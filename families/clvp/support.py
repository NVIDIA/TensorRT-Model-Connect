# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint and task discovery."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("clvp",),
    architectures=("ClvpModelForConditionalGeneration",),
    tasks=("text_to_speech",),
    default_task="text_to_speech",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)
