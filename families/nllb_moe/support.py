# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NLLB-MoE support declaration."""

from tensorrt_model_connect.model_support import family_support


_describe = family_support(
    model_types=("nllb-moe",),
    tasks=("text_encoder_decoder_hidden_states",),
    default_task="text_encoder_decoder_hidden_states",
)


def describe(metadata):
    if metadata.architectures != ("NllbMoeModel",):
        return None
    return _describe(metadata)
