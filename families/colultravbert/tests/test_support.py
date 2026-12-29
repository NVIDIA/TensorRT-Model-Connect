# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.colultravbert.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_exact_owner_and_meaningful_default():
    support = describe(ModelMetadata(config={"architectures": ["UltraVBertModel"]}, model_index={}))
    assert support.tasks == ("text_image_to_relevance",)
    assert support.default_task == "text_image_to_relevance"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}


def test_other_models_are_not_claimed():
    for name in [
        "PaliGemmaForConditionalGeneration",
        "ColPaliForRetrieval",
        "ColQwen2ForRetrieval",
    ]:
        assert describe(ModelMetadata(config={"architectures": [name]}, model_index={})) is None
