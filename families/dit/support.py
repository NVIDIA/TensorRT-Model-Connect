# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model and task discovery for class-conditional DiT pipelines."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    pipeline_classes=("DiTPipeline",),
    tasks=("text_to_image",),
    default_task="text_to_image",
    default_precision="fp32",
    variants=(
        Variant(precision="fp32"),
        Variant(precision="bf16"),
        Variant(precision="fp16"),
    ),
)
