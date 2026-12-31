# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership and default Task tests."""

from families.roberta_prelayernorm.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_masked_language_model_has_its_own_owner():
    found = describe(ModelMetadata(config={"model_type": "roberta-prelayernorm",
        "architectures": ["RobertaPreLayerNormForMaskedLM"]}, model_index={}))
    assert found.tasks == ("masked_text_to_token_scores",)
    assert found.default_task == "masked_text_to_token_scores"
    assert found.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in found.variants} == {
        ("fp16", None),
        ("fp32", None),
    }


def test_other_roberta_heads_are_not_claimed():
    for architecture in ("RobertaForMaskedLM", "RobertaPreLayerNormForCausalLM"):
        assert describe(ModelMetadata(config={"architectures": [architecture]}, model_index={})) is None
