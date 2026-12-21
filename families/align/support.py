# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model and Task discovery for standalone ALIGN checkpoints."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("align",),
    architectures=("AlignModel",),
    tasks=("text_image_to_relevance",),
    default_task="text_image_to_relevance",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)
