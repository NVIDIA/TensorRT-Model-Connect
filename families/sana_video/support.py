# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model and task declarations for the SANA-Video family."""

from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    pipeline_classes=("SanaVideoPipeline",),
    tasks=("text_to_video",),
    default_task="text_to_video",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp32"),
        Variant(precision="bf16", quantization="fp8"),
    ),
)
