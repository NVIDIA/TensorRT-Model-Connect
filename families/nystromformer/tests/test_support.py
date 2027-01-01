# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.nystromformer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_support_uses_the_masked_text_task():
    metadata = ModelMetadata(
        config={"model_type": "nystromformer", "architectures": ["NystromformerForMaskedLM"]},
        model_index={},
    )
    support = describe(metadata)
    assert support.tasks == ("masked_text_to_token_scores",)
    assert support.default_task == "masked_text_to_token_scores"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }


def test_support_does_not_claim_other_model_types():
    metadata = ModelMetadata(config={"model_type": "albert"}, model_index={})
    assert describe(metadata) is None


def test_support_does_not_claim_nystromformer_classifiers():
    metadata = ModelMetadata(
        config={
            "model_type": "nystromformer",
            "architectures": ["NystromformerForSequenceClassification"],
        },
        model_index={},
    )
    assert describe(metadata) is None
