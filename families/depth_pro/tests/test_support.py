# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.depth_pro.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_metric_depth_identity():
    for config in (
        {"model_type": "depth_pro"},
        {"architectures": ["DepthProForDepthEstimation"]},
    ):
        support = describe(ModelMetadata(config=config, model_index={}))
        assert support.tasks == ("image_to_metric_geometry",)
        assert support.default_task == "image_to_metric_geometry"
        assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "dpt"}, model_index={})) is None


def test_requested_testcases_are_collected(request):
    from families.depth_pro.tests.test_e2e import check_testcase_selection

    check_testcase_selection(request)
