# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.nllb_moe.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_base_model_resolves_to_both_hidden_state_axes():
    family, support = resolve_family(
        ModelMetadata({"model_type": "nllb-moe", "architectures": ["NllbMoeModel"]}, {})
    )
    assert family == "nllb_moe"
    assert support.default_task == "text_encoder_decoder_hidden_states"
    assert support.tasks == (support.default_task,)
    assert support.default_precision == "fp32"


def test_conditional_generation_head_is_not_owned():
    assert (
        describe(
            ModelMetadata(
                {"model_type": "nllb-moe", "architectures": ["NllbMoeForConditionalGeneration"]},
                {},
            )
        )
        is None
    )
