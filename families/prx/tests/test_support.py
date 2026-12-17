# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.prx.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_prx_pipeline_resolves_to_text_to_image():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "PRXPipeline"})
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"


def test_pixel_pipeline_and_bare_transformer_are_not_claimed():
    assert (
        describe(ModelMetadata(config={}, model_index={"_class_name": "PRXPixelPipeline"})) is None
    )
    assert (
        describe(ModelMetadata(config={"_class_name": "PRXTransformer2DModel"}, model_index={}))
        is None
    )
