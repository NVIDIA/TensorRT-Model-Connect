# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.hyperclovax_vision.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_exact_vision_metadata_resolves_to_spatial_features():
    metadata = ModelMetadata(
        {
            "model_type": "hyperclovax_vision_v2",
            "architectures": ["HyperCLOVAXVisionV2ForConditionalGeneration"],
        },
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "hyperclovax_vision"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="hyperclovax"), {})) is None
