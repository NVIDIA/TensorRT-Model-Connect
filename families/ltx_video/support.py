# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for ltx_video."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("ltx", "ltx-video", "ltx_video", "ltxpipeline", "ltxvideo"),
    pipeline_classes=("LTXPipeline",),
    tasks=("text_to_video", "text_to_image", "image_generation"),
    default_task="text_to_video",
)
