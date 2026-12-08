# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("granite4_vision",),
    architectures=("Granite4VisionForConditionalGeneration",),
    tasks=("vision_language_generation",),
    default_task="vision_language_generation",
    default_precision="fp32",
)
