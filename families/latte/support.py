# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model ownership for the Latte text-to-video pipeline."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    pipeline_classes=("LattePipeline",),
    tasks=("text_to_video",),
    default_task="text_to_video",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)
