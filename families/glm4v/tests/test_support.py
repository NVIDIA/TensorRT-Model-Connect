# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.glm4v.support import describe


def test_glm4v_owner():
    family, support = resolve_family(ModelMetadata(config={"model_type": "glm4v"}, model_index={}))
    assert family == "glm4v" and support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
    assert describe(ModelMetadata(config={"model_type": "glm4v_moe"}, model_index={})) is None
