# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.longt5.support import describe


def test_longt5_has_a_distinct_native_owner():
    metadata = ModelMetadata(
        {
            "model_type": "longt5",
            "architectures": ["LongT5ForConditionalGeneration"],
            "encoder_attention_type": "transient-global",
        },
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "longt5"
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_task == "conditional_text_generation"
    assert support.default_precision == "fp32"


def test_longt5_does_not_claim_a_different_attention_layout_or_head():
    for architecture, attention in (
        ("LongT5ForConditionalGeneration", "local"),
        ("LongT5EncoderModel", "transient-global"),
    ):
        assert describe(ModelMetadata({
            "model_type": "longt5",
            "architectures": [architecture],
            "encoder_attention_type": attention,
        }, {})) is None
