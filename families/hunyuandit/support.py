# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model and task discovery for the HunyuanDiT pipeline."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    pipeline_classes=("HunyuanDiTPipeline",),
    tasks=("text_to_image",),
    default_task="text_to_image",
    default_precision="bf16",
)
