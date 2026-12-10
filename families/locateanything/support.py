# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for locateanything."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("locateanything",),
    tasks=("images_text_to_text", "text_continuation", "vision_language_generation"),
    default_task="images_text_to_text",
)
