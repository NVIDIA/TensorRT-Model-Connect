# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.mlcd.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_vision_backbone_resolves_to_pooled_features():
    family, support = resolve_family(
        ModelMetadata({"model_type": "mlcd", "architectures": ["MLCDVisionModel"]}, {})
    )
    assert family == "mlcd"
    assert support.default_task == "image_to_pooled_features"
    assert support.default_precision == "fp32"
    assert (
        describe(ModelMetadata({"model_type": "clip", "architectures": ["CLIPVisionModel"]}, {}))
        is None
    )
