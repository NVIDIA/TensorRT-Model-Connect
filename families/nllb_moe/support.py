# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NLLB-MoE support declaration."""

from tensorrt_model_connect.model_support import Variant, family_support


_describe = family_support(
    model_types=("nllb-moe",),
    tasks=("text_encoder_decoder_hidden_states",),
    default_task="text_encoder_decoder_hidden_states",
    # fp16 is about 5x faster than fp32 on B300 and fits a B200; --precision
    # fp32 still builds the float32 graph.
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)


def describe(metadata):
    if metadata.architectures != ("NllbMoeModel",):
        return None
    return _describe(metadata)
