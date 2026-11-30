# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.cosmos2_video.model import SpatialRepeat


def test_checkpoint_has_one_owner():
    family, support = resolve_family(
        ModelMetadata({"model_size": "2b"}, {"_class_name": "Cosmos2VideoToWorldPipeline"})
    )
    assert family == "cosmos2_video"
    assert support.tasks == ("initial_image_text_to_video",)


def test_integer_spatial_upsampling_preserves_nearest_exact():
    values = torch.randn(2, 3, 7, 9)
    expected = torch.nn.functional.interpolate(values, scale_factor=(2, 2), mode="nearest-exact")
    assert torch.equal(SpatialRepeat()(values), expected)
