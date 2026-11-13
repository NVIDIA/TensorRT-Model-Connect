# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.gpt_neox_japanese.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_japanese_checkpoint_has_a_distinct_token_feature_owner():
    metadata = ModelMetadata(
        {"model_type": "gpt_neox_japanese", "architectures": ["GPTNeoXJapaneseForCausalLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "gpt_neox_japanese"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="gpt_neox"), {})) is None
