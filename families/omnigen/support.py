# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task registration for the Diffusers OmniGen v1 pipeline."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    pipeline_classes=("OmniGenPipeline",),
    tasks=("images_text_to_image_edit",),
    default_task="images_text_to_image_edit",
    default_precision="bf16",
    variants=(Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8")),
)
