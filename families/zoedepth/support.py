# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ownership of BEiT-backed ZoeDepth checkpoints."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("zoedepth",),
    architectures=("ZoeDepthForDepthEstimation",),
    tasks=("monocular_depth",),
    default_task="monocular_depth",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)
