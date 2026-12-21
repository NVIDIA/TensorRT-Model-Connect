# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for causal MPT checkpoints."""

from tensorrt_model_connect.model_support import Variant, family_support


describe = family_support(
    architectures=("MPTForCausalLM", "MptForCausalLM"),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)
