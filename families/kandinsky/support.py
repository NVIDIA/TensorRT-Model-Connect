# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route the Kandinsky 2.1 decoder checkpoint to its text-to-image Task."""

from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    pipeline_classes=("KandinskyPipeline",),
    tasks=("text_to_image",),
    default_task="text_to_image",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)
