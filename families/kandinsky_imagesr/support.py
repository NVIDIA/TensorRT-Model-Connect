# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for Kandinsky ImageSR 2.0."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    pipeline_classes=("KandinskyImageSRPipeline",),
    tasks=("images_text_to_image_edit",),
    default_task="images_text_to_image_edit",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)
