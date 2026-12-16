# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model recognition and build defaults."""

from tensorrt_model_connect.model_support import Variant, family_support

TASKS = ("text_to_token_features", "text_to_pooled_features")

describe = family_support(
    model_types=("squeezebert",),
    architectures=("SqueezeBertModel",),
    tasks=TASKS,
    default_task="text_to_token_features",
    variants=(Variant(precision="fp32"),),
)
