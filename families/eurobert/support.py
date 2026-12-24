# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for eurobert."""

from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    architectures=("EuroBertForTokenClassification",),
    tasks=("text_to_head_scores",),
    default_task="text_to_head_scores",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)
