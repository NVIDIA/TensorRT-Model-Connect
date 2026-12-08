# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

_family = family_support(
    model_types=("lightglue",),
    architectures=("LightGlueForKeypointMatching",),
    tasks=("images_to_keypoint_matches",),
    default_task="images_to_keypoint_matches",
    default_precision="fp32",
)


def describe(metadata):
    detector = metadata.config.get("keypoint_detector_config")
    if not isinstance(detector, dict) or detector.get("model_type", "superpoint") != "superpoint":
        return None
    return _family(metadata)
