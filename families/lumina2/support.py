# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task support for Lumina-Image 2.0 Diffusers checkpoints."""

from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    pipeline_classes=("Lumina2Pipeline",),
    tasks=("text_to_image",),
    default_task="text_to_image",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="bf16", quantization="fp8"),
        Variant(precision="fp32"),
    ),
)
