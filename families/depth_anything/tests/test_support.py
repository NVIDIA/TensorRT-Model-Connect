# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.depth_anything.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_depth_anything_v2_advertises_relative_depth():
    support = describe(ModelMetadata(
        config={"model_type": "depth_anything", "architectures": ["DepthAnythingForDepthEstimation"]},
        model_index={},
    ))
    assert support is not None
    assert support.default_task == "image_to_relative_depth"
    assert support.tasks == ("image_to_relative_depth",)
    assert describe(ModelMetadata(config={"model_type": "dpt"}, model_index={})) is None
