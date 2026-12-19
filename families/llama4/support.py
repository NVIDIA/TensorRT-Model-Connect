# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned model and task support for llama4."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("llama4",),
    architectures=("Llama4ForConditionalGeneration",),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)
