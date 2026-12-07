# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model and task ownership for the original ERNIE 4.5 VL checkpoint."""

from tensorrt_model_connect.model_support import Variant, family_support

from .config import ARCHITECTURE, MODEL_TYPE

describe = family_support(
    model_types=(MODEL_TYPE,),
    architectures=(ARCHITECTURE,),
    tasks=("images_text_to_text", "video_text_to_text"),
    default_task="images_text_to_text",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)
