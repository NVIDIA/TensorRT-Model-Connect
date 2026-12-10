# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family discovery for the standard SkyReels V2 text-to-video pipeline."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    pipeline_classes=("SkyReelsV2Pipeline",),
    tasks=("text_to_video",),
    default_task="text_to_video",
    default_precision="bf16",
)
