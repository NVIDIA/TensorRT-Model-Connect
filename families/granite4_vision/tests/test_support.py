# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.granite4_vision.support import describe


def test_granite4_vision_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "granite4_vision"}, model_index={})
    )
    assert family == "granite4_vision" and support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text", "vision_language_generation")
    assert describe(ModelMetadata(config={"model_type": "mistral"}, model_index={})) is None
