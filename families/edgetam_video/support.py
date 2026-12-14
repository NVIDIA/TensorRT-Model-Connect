# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for EdgeTAM video tracking."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("edgetam_video",),
    architectures=("EdgeTamVideoModel",),
    tasks=(
        "frames_points_to_mask_tracks",
        "frames_box_to_mask_tracks",
        "frames_mask_to_mask_tracks",
    ),
    default_task="frames_points_to_mask_tracks",
    default_precision="fp32",
)
