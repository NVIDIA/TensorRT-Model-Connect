# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint identity of the Reformer causal language model."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    architectures=("ReformerModelWithLMHead",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)
