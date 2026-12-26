# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize SegGPT segmentation checkpoints."""

from tensorrt_model_connect.model_support import family_support

TASK = "image_mask_exemplar_to_semantic_segmentation"

describe = family_support(
    architectures=("SegGptForImageSegmentation",),
    tasks=(TASK,),
    default_task=TASK,
    default_precision="fp16",
)
