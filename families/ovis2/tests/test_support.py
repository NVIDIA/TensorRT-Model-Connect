# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.ovis2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_ovis2_resolves_to_aligned_spatial_features():
    metadata = ModelMetadata(
        {"model_type": "ovis2", "architectures": ["Ovis2ForConditionalGeneration"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "ovis2"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp16"
    assert [variant.precision for variant in support.variants] == ["fp16", "fp32"]
    assert describe(ModelMetadata(dict(metadata.config, model_type="llama"), {})) is None
