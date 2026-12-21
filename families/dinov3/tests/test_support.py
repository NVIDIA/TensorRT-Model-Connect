# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from families.dinov3.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize("identity", ["dinov3_vit", "dinov3_convnext", "vit_small_patch16_dinov3_qkvb"])
def test_feature_checkpoint_task(identity):
    support = describe(ModelMetadata(config={"model_type": identity}, model_index={}))
    assert support is not None
    assert support.default_task == "image_to_token_and_pooled_features"
    assert "image_features" in support.tasks
    assert describe(ModelMetadata(config={"model_type": "dinov2"}, model_index={})) is None
