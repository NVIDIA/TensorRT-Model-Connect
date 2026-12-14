# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.rembert.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize("architecture", [None, "RemBertModel"])
def test_encoder_has_its_own_token_feature_task(architecture):
    config = {"model_type": "rembert"}
    if architecture:
        config["architectures"] = [architecture]
    family, support = resolve_family(ModelMetadata(config, {}))
    assert family == "rembert"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"


def test_language_heads_and_other_encoders_are_not_claimed():
    for architecture in ("RemBertForMaskedLM", "RemBertForCausalLM"):
        assert (
            describe(ModelMetadata({"model_type": "rembert", "architectures": [architecture]}, {}))
            is None
        )
    assert (
        describe(ModelMetadata({"model_type": "bert", "architectures": ["BertModel"]}, {})) is None
    )
