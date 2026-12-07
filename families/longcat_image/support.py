# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity for the LongCat image editing pipeline."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    pipeline_classes=("LongCatImageEditPipeline",),
    tasks=("images_text_to_image_edit",),
    default_task="images_text_to_image_edit",
    default_precision="bf16",
)
