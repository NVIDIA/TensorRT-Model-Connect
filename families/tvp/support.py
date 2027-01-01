# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify checkpoints for the TVP grounding head."""

from tensorrt_model_connect.model_support import family_support

TASK = "text_video_to_temporal_span"

describe = family_support(
    architectures=("TvpForVideoGrounding",),
    tasks=(TASK,),
    default_task=TASK,
    default_precision="fp16",
)
