# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify CPM-Ant causal-language checkpoints."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

_ARCHITECTURES = ("CPMAntForCausalLM", "CpmAntForCausalLM")
_describe = family_support(
    model_types=("cpmant",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def describe(metadata: ModelMetadata):
    if metadata.model_type != "cpmant" or not metadata.architectures:
        return None
    if any(name not in _ARCHITECTURES for name in metadata.architectures):
        return None
    return _describe(metadata)
