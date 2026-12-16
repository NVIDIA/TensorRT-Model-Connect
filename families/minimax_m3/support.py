# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact MiniMax M3 sparse checkpoint ownership."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("minimax_m3_vl",),
    architectures=("MiniMaxM3SparseForConditionalGeneration",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)
