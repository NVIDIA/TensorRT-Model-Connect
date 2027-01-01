# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

PRECISIONS = ("bf16", "fp32")

describe = family_support(
    pipeline_classes=("VisualClozePipeline",),
    tasks=("images_text_to_image_edit",),
    default_task="images_text_to_image_edit",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp32"),
        Variant(precision="bf16", quantization="fp8"),
    ),
)
