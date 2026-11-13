# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.doge.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_doge_resolves_to_token_features_without_generation():
    metadata = ModelMetadata({"model_type": "doge", "architectures": ["DogeForCausalLM"]}, {})
    family, support = resolve_family(metadata)
    assert family == "doge"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata(
                dict(metadata.config, architectures=["DogeForSequenceClassification"]), {}
            )
        )
        is None
    )
