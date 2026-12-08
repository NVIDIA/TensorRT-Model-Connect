# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense GLM4 checkpoint and Task selection."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    architectures=("Glm4ForCausalLM",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
)
