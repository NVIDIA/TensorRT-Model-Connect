# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned support declaration for EXAONE 4.5."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("exaone4_5",),
    architectures=("Exaone4_5_ForConditionalGeneration",),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="bf16",
)
