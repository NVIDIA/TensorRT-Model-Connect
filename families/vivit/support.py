# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    model_types=("vivit",),
    architectures=("VivitForVideoClassification",),
    tasks=("video_classification",),
    default_task="video_classification",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)
