# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.deepseek_vl_hybrid.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize(
    "identity",
    [
        {"model_type": "deepseek_vl_hybrid"},
        {"architectures": ["DeepseekVLHybridForConditionalGeneration"]},
    ],
)
def test_resolve_deepseek_vl_hybrid(identity):
    family, support = resolve_family(ModelMetadata(config=identity, model_index={}))
    assert family == "deepseek_vl_hybrid"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"


def test_siglip_only_deepseek_vl_is_separate():
    metadata = ModelMetadata(
        config={
            "model_type": "deepseek_vl",
            "architectures": ["DeepseekVLForConditionalGeneration"],
        },
        model_index={},
    )
    assert describe(metadata) is None
