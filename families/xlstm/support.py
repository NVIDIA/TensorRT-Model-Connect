# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("xlstm",),
    architectures=("xLSTMForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp32"),
        Variant(precision="bf16", quantization="fp8"),
    ),
)
