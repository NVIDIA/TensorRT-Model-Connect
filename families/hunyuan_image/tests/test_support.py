# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.hunyuan_image.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_hunyuanimage_base_pipeline_resolves_once():
    family, support = resolve_family(
        ModelMetadata(config={}, model_index={"_class_name": "HunyuanImagePipeline"})
    )
    assert family == "hunyuan_image"
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"


def test_hunyuanimage_describes_its_own_default_task():
    result = describe(ModelMetadata(config={}, model_index={"_class_name": "HunyuanImagePipeline"}))
    assert result is not None
    assert result.default_task == "text_to_image"


def test_hunyuanimage_does_not_claim_other_pipelines_or_standalone_components():
    for pipeline in ("HunyuanDiTPipeline", "HunyuanImageRefinerPipeline", "HunyuanVideoPipeline"):
        assert describe(ModelMetadata(config={}, model_index={"_class_name": pipeline})) is None
    assert (
        describe(
            ModelMetadata(config={"_class_name": "HunyuanImageTransformer2DModel"}, model_index={})
        )
        is None
    )
