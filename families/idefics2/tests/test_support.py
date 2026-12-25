# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.idefics2.support import describe


def test_idefics2_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "idefics2"}, model_index={})
    )
    assert family == "idefics2" and support.default_task == "images_text_to_text"
    assert support.tasks == ("images_text_to_text", "vision_language_generation")
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "mistral"}, model_index={})) is None
