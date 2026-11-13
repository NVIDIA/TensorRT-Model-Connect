# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.lxmert.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_encoder_has_its_own_token_feature_task():
    metadata = ModelMetadata({"model_type": "lxmert", "architectures": ["LxmertModel"]}, {})
    family, support = resolve_family(metadata)
    assert family == "lxmert"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"


def test_decoder_and_ordinary_bert_are_not_claimed():
    assert (
        describe(
            ModelMetadata({"model_type": "lxmert", "architectures": ["BertGenerationDecoder"]}, {})
        )
        is None
    )
    assert (
        describe(
            ModelMetadata(
                {
                    "model_type": "lxmert",
                    "architectures": ["LxmertModel"],
                    "is_decoder": True,
                },
                {},
            )
        )
        is None
    )
    assert (
        describe(ModelMetadata({"model_type": "bert", "architectures": ["BertModel"]}, {})) is None
    )
