# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_backbone_resolves_to_its_own_feature_task():
    metadata = ModelMetadata(
        config={"model_type": "data2vec-vision", "architectures": ["Data2VecVisionModel"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "data2vec_vision"
    assert support.default_task == "image_to_token_features"
    assert support.tasks == ("image_to_token_features",)
    assert support.default_precision == "fp32"
