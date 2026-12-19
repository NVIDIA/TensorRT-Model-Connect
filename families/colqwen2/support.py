# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("colqwen2",),
    architectures=("ColQwen2ForRetrieval",),
    tasks=("multi_vector_retrieval",),
    default_task="multi_vector_retrieval",
    default_precision="fp32",
)
