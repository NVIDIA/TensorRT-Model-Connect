# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlauBERT checkpoint identity and default task discovery."""

from families.flaubert.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_support_claims_only_language_model_head():
    metadata = ModelMetadata(config={
        "model_type": "flaubert",
        "architectures": ["FlaubertWithLMHeadModel"],
    }, model_index={})
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "masked_text_to_token_scores"
    assert support.tasks == ("masked_text_to_token_scores",)


def test_support_rejects_base_and_unknown_heads():
    for model_type, head in (("flaubert", "FlaubertModel"),
                             ("flaubert", "FlaubertForSequenceClassification"),
                             ("xlm", "FlaubertWithLMHeadModel")):
        metadata = ModelMetadata(
            config={"model_type": model_type, "architectures": [head]}, model_index={}
        )
        assert describe(metadata) is None
