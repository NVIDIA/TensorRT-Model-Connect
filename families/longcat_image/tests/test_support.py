# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.longcat_image.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_edit_is_the_only_supported_task():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "LongCatImageEditPipeline"})
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_task == "images_text_to_image_edit"
    assert support.default_precision == "bf16"


def test_generator_and_bare_denoiser_are_not_claimed():
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "LongCatImagePipeline"})) is None
    assert describe(ModelMetadata(config={"_class_name": "LongCatImageTransformer2DModel"}, model_index={})) is None
