# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity for the official Diffusers Transfer2.5 pipeline."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    pipeline_classes=("Cosmos2_5_TransferPipeline",),
    tasks=("video_text_to_video_edit",),
    default_task="video_text_to_video_edit",
    default_precision="bf16",
)
