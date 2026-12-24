# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.vivit.support import describe


def test_video_owner():
    family, support = resolve_family(ModelMetadata(config={"model_type": "vivit"}, model_index={}))
    assert family == "vivit" and support.default_task == "video_classification"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "vit"}, model_index={})) is None
