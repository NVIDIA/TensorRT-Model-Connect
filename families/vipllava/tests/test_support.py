# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.vipllava.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_vipllava_resolves_to_aligned_spatial_features():
    metadata = ModelMetadata(
        {"model_type": "vipllava", "architectures": ["VipLlavaForConditionalGeneration"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "vipllava"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="llama"), {})) is None
