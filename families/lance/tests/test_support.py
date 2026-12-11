# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.lance.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_lance_image_and_text_continuation():
    for config in ({"model_type": "lance"}, {"model_name": "Lance", "organization": "bytedance-research"}):
        supported = describe(ModelMetadata(config=config, model_index={}))
        assert supported.default_task == "images_text_to_text"
        assert supported.tasks == ("images_text_to_text", "text_continuation", "vision_language_generation")
    assert describe(ModelMetadata(config={"model_type": "qwen2_vl"}, model_index={})) is None
