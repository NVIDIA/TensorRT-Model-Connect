# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.shieldgemma2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_shieldgemma2_classifier_owns_image_to_class_scores():
    support = describe(
        ModelMetadata(
            {"model_type": "shieldgemma2", "architectures": ["ShieldGemma2ForImageClassification"]},
            {},
        )
    )
    assert support is not None
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "bf16"
    assert [(v.precision, v.quantization, v.status) for v in support.variants] == [
        ("bf16", None, "supported"),
        ("fp32", None, "experimental"),
    ]


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [
        ("gemma3", "Gemma3ForConditionalGeneration"),
        ("gemma3_text", "Gemma3ForCausalLM"),
        ("gemma3n", "Gemma3nForConditionalGeneration"),
        ("paligemma", "PaliGemmaForConditionalGeneration"),
        ("shieldgemma2", "Gemma3ForConditionalGeneration"),
        ("shieldgemma2", "ShieldGemma2Model"),
    ],
)
def test_other_families_and_heads_are_not_claimed(model_type, architecture):
    assert (
        describe(
            ModelMetadata(
                {"model_type": model_type, "architectures": [architecture]},
                {},
            )
        )
        is None
    )
