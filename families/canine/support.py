# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for the CANINE base encoder."""

from tensorrt_model_connect.model_support import Variant, family_support

TASKS = ("text_to_token_features", "text_to_pooled_features")

describe = family_support(
    architectures=("CanineModel",),
    tasks=TASKS,
    default_task="text_to_token_features",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)
