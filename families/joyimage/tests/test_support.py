# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.joyimage.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_base_pipeline_resolves_to_image_editing():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "JoyImageEditPipeline"})
    family, support = resolve_family(metadata)
    assert family == "joyimage"
    assert support.default_task == "images_text_to_image_edit"
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_precision == "bf16"


def test_plus_pipeline_and_conditioning_encoder_are_outside_family():
    plus = ModelMetadata(config={}, model_index={"_class_name": "JoyImageEditPlusPipeline"})
    encoder = ModelMetadata(config={"model_type": "qwen3_vl"}, model_index={})
    assert describe(plus) is None
    assert describe(encoder) is None
