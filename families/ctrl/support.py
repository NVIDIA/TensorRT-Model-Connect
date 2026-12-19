# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity of the Salesforce CTRL causal language model."""

from tensorrt_model_connect.model_support import ModelMetadata, family_support

_describe = family_support(
    model_types=("ctrl",),
    architectures=("CTRLLMHeadModel",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="fp32",
)


def describe(metadata: ModelMetadata):
    # The released causal checkpoint predates the architectures field. When a
    # checkpoint names a head explicitly, it must match this Task.
    if metadata.model_type != "ctrl" or metadata.config.get(
        "architectures", ["CTRLLMHeadModel"]
    ) != ["CTRLLMHeadModel"]:
        return None
    return _describe(metadata)
