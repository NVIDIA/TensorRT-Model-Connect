# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import Variant, family_support

PRECISIONS = ("fp16", "fp32")

describe = family_support(
    pipeline_classes=("AudioLDM2Pipeline",),
    tasks=("audio_diffusion_generation",),
    default_task="audio_diffusion_generation",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)
