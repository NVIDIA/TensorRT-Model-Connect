# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M2 uses its own per-layer Q/K normalization and sigmoid router."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("minimax_m2",),
    architectures=("MiniMaxM2ForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="fp32",
    variants=(Variant(precision="fp32"), Variant(precision="fp32", quantization="fp8")),
)
