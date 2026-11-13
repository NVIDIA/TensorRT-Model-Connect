# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.deimv2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_deimv2_has_a_fixed_label_detection_default():
    support = describe(ModelMetadata(config={"model_type": "deimv2"}, model_index={}))
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == "image_to_boxes"


def test_related_detectors_have_different_owners():
    for model in ("rt_detr_v2", "rt_detr", "dfine", "dinov3_vit"):
        assert describe(ModelMetadata(config={"model_type": model}, model_index={})) is None
