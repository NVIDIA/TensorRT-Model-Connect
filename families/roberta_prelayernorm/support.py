# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Masked-language-model ownership for the pre-layer-norm RoBERTa."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    architectures=("RobertaPreLayerNormForMaskedLM",),
    tasks=("masked_text_to_token_scores",),
    default_task="masked_text_to_token_scores",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
    ),
)
