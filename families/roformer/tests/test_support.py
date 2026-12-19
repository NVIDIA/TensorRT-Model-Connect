# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free identity and variant support checks for RoFormer."""

import pytest

from families.roformer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, Variant


def test_support_claims_bidirectional_roformer_masked_lm():
    metadata = ModelMetadata(
        config={"model_type": "roformer", "architectures": ["RoFormerForMaskedLM"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("masked_text_to_token_scores",)
    assert support.default_task == "masked_text_to_token_scores"
    assert support.default_precision == "fp32"
    assert support.variants == (
        Variant(precision="fp32"),
        Variant(precision="fp16"),
        Variant(precision="bf16"),
        Variant(precision="fp32", quantization="fp8"),
    )


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "roformer", "architectures": ["RoFormerModel"]},
        {"model_type": "roformer", "architectures": "RoFormerForMaskedLM"},
        {"model_type": "roformer", "architectures": ["RoFormerForCausalLM"]},
        {"model_type": "roformer", "architectures": ["RoFormerForSequenceClassification"]},
        {"model_type": "bert", "architectures": ["RoFormerForMaskedLM"]},
        {"model_type": "roformer", "architectures": ["RoFormerForMaskedLM"], "is_decoder": True},
        {"model_type": "roformer", "architectures": ["RoFormerForMaskedLM"], "is_decoder": 1},
        {
            "model_type": "roformer",
            "architectures": ["RoFormerForMaskedLM"],
            "add_cross_attention": True,
        },
    ],
)
def test_support_rejects_non_mlm_and_decoder_configs(config):
    assert describe(ModelMetadata(config=config, model_index={})) is None
