# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.hiera.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_backbone_resolves_to_pooled_features():
    family, support = resolve_family(
        ModelMetadata({"model_type": "hiera", "architectures": ["HieraModel"]}, {})
    )
    assert family == "hiera"
    assert support.default_task == "image_to_pooled_features"
    assert support.default_precision == "fp16"
    assert {variant.precision for variant in support.variants} == {"fp16", "fp32"}


def test_classifier_and_mae_heads_are_not_claimed():
    for architecture in ("HieraForImageClassification", "HieraForPreTraining"):
        assert (
            describe(ModelMetadata({"model_type": "hiera", "architectures": [architecture]}, {}))
            is None
        )
