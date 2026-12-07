# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for MM Grounding DINO."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("mm-grounding-dino",),
    architectures=("MMGroundingDinoForObjectDetection",),
    tasks=("image_text_to_boxes",),
    default_task="image_text_to_boxes",
    default_precision="fp16",
)
