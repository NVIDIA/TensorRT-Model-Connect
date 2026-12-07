# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.upernet.support import describe


def test_support_requires_upernet_swin():
    config = {"model_type": "upernet", "backbone_config": {"model_type": "swin"}}
    support = describe(ModelMetadata(config=config, model_index={}))
    assert support.default_task == "segmentation"
    assert support.tasks == ("segmentation",)
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "swin"}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "upernet", "backbone_config": {"model_type": "convnext"}}, model_index={})) is None
