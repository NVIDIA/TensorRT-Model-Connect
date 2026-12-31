# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free semantic Task discovery for MetaCLIP 2."""

from families.metaclip_2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_model_type_resolves_relevance():
    support = describe(ModelMetadata(config={"model_type": "metaclip_2"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_image_to_relevance",)
    assert support.default_task == "text_image_to_relevance"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}


def test_architecture_resolves_relevance():
    support = describe(ModelMetadata(config={"architectures": ["MetaClip2Model"]}, model_index={}))
    assert support is not None
    assert support.default_task == "text_image_to_relevance"


def test_clip_is_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "clip"}, model_index={})) is None


def test_classification_head_is_not_claimed_for_relevance():
    metadata = ModelMetadata(
        config={
            "model_type": "metaclip_2",
            "architectures": ["MetaClip2ForImageClassification"],
        },
        model_index={},
    )
    assert describe(metadata) is None
