# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and task support for DepthPro."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("depth_pro",),
    architectures=("DepthProForDepthEstimation",),
    tasks=("image_to_metric_geometry",),
    default_task="image_to_metric_geometry",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)
