# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.dfine.support import describe


def test_dfine_owner_and_detection_task():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "d_fine", "architectures": ["DFineForObjectDetection"]},
            model_index={},
        )
    )
    assert family == "dfine" and support.default_task == "object_detection"
    assert describe(ModelMetadata(config={"model_type": "rt_detr_v2"}, model_index={})) is None
