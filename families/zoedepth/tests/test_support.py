# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.zoedepth.support import describe


def test_zoedepth_owner_and_metric_task():
    metadata = ModelMetadata(
        config={"model_type": "zoedepth", "architectures": ["ZoeDepthForDepthEstimation"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "zoedepth" and support.default_task == "monocular_depth"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
    }
    assert describe(ModelMetadata(config={"model_type": "depth_anything"}, model_index={})) is None
