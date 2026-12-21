# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("bros",),
    architectures=("BrosModel",),
    tasks=("document_tokens_to_token_and_pooled_features",),
    default_task="document_tokens_to_token_and_pooled_features",
    default_precision="fp32",
)
