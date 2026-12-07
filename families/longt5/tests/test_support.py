# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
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
    assert support.default_precision == "bf16"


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


@pytest.mark.parametrize("precision", ["fp16", "int8"])
def test_build_refuses_other_precisions(tmp_path, precision):
    from tensorrt_model_connect import BuildRequest

    from families.longt5.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "longt5.bundle",
        family="longt5",
        task="conditional_text_generation",
        backend="trt",
        precision=precision,
        max_sequence_length=4096,
    )
    with pytest.raises(ValueError, match="bf16 and fp32"):
        build(request, None)
