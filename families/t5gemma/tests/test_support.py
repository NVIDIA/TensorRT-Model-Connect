# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tensorrt_model_connect.model_support import ModelMetadata

from families.t5gemma.support import describe


def test_conditional_generation_checkpoint():
    metadata = ModelMetadata(
        {"model_type": "t5gemma", "architectures": ["T5GemmaForConditionalGeneration"]},
        {},
    )
    support = describe(metadata)

    assert support is not None
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_task == "conditional_text_generation"
    assert support.default_precision == "fp32"


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [
        ("t5gemma", "T5GemmaEncoderModel"),
        ("t5gemma", "T5GemmaForSequenceClassification"),
        ("t5gemma", "T5GemmaForTokenClassification"),
        ("t5gemma2", "T5Gemma2ForConditionalGeneration"),
        ("t5", "T5ForConditionalGeneration"),
        ("unknown", "T5GemmaForConditionalGeneration"),
    ],
)
def test_reject_other_model_types_and_heads(model_type, architecture):
    metadata = ModelMetadata({"model_type": model_type, "architectures": [architecture]}, {})
    assert describe(metadata) is None
