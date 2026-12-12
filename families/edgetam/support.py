# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and task ownership for EdgeTAM."""

from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    model_types=("edgetam",),
    architectures=("EdgeTamModel",),
    tasks=("image_points_to_masks", "image_box_to_masks"),
    default_task="image_points_to_masks",
    default_precision="fp32",
    variants=(Variant(precision="fp32"), Variant(precision="fp16")),
)
