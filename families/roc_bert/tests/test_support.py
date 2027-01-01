# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support resolution tests for the RoCBert family."""

from families.roc_bert.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_roc_bert_pretraining_resolves_to_single_owner():
    metadata = ModelMetadata(
        {"model_type": "roc_bert", "architectures": ["RoCBertForPreTraining"]},
        {},
    )
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "masked_text_to_token_scores"
    assert support.tasks == (
        "masked_text_to_token_scores",
        "text_to_pooled_features",
        "text_to_token_features",
    )
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
    }
    family, resolved = resolve_family(metadata)
    assert family == "roc_bert"
    assert resolved == support


def test_roc_bert_rejects_other_heads_and_model_types():
    for config in (
        {"model_type": "roc_bert", "architectures": ["RoCBertForSequenceClassification"]},
        {"model_type": "roc_bert", "architectures": ["RoCBertForTokenClassification"]},
        {"model_type": "roc_bert", "architectures": ["RoCBertForQuestionAnswering"]},
        {"model_type": "roc_bert", "architectures": ["RoCBertForCausalLM"]},
        {"model_type": "roc_bert", "architectures": ["RoCBertModel"]},
        {"model_type": "roc_bert", "architectures": ["RoCBertForPreTraining", "RoCBertModel"]},
        {"model_type": "roc_bert", "architectures": []},
        {"model_type": "roc_bert", "architectures": "RoCBertForPreTraining"},
        {"model_type": "bert", "architectures": ["RoCBertForPreTraining"]},
    ):
        assert describe(ModelMetadata(config, {})) is None
