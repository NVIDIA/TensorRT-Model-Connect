# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, Variant


def test_omnigen_edit_support():
    from families.omnigen.support import describe

    support = describe(ModelMetadata(config={}, model_index={"_class_name": "OmniGenPipeline"}))
    assert support is not None
    assert support.tasks == ("images_text_to_image_edit",)
    assert support.default_task == "images_text_to_image_edit"
    assert support.default_precision == "bf16"
    assert support.variants == (Variant(precision="bf16"), Variant(precision="bf16", quantization="fp8"))


def test_bare_transformer_and_omnigen2_are_not_claimed():
    from families.omnigen.support import describe

    assert describe(ModelMetadata(config={"_class_name": "OmniGenTransformer2DModel"}, model_index={})) is None
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "OmniGen2Pipeline"})) is None
