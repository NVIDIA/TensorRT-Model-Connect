# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Granite 4.0 Hybrid checkpoint identity and supported task."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("granitemoehybrid",),
    architectures=("GraniteMoeHybridForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)
