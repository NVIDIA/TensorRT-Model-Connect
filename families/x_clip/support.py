# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face metadata and Task ownership for X-CLIP."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("xclip",),
    architectures=("XCLIPModel",),
    tasks=("text_video_to_relevance",),
    default_task="text_video_to_relevance",
    default_precision="fp16",
)
