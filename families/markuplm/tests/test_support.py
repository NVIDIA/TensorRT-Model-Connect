# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.markuplm.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_markup_checkpoint_resolves_to_default_xpath_token_features():
    metadata = ModelMetadata(
        {"model_type": "markuplm", "architectures": ["MarkupLMForPretraining"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "markuplm"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="roberta"), {})) is None
