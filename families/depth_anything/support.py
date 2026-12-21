# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for Depth Anything."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("depth_anything",),
    architectures=("DepthAnythingForDepthEstimation",),
    tasks=("image_to_relative_depth",),
    default_task="image_to_relative_depth",
)
