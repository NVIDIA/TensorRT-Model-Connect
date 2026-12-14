# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint ownership for Mirage vision-language models."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("mirage",),
    required_files=("mirage.cact",),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)
