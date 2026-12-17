# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.hunyuan_video1_5.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_hunyuan_video1_5_pipeline_resolves_once():
    family, support = resolve_family(
        ModelMetadata(config={}, model_index={"_class_name": "HunyuanVideo15Pipeline"})
    )
    assert family == "hunyuan_video1_5"
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "bf16"


def test_hunyuan_video1_5_describes_its_own_default_task():
    result = describe(
        ModelMetadata(config={}, model_index={"_class_name": "HunyuanVideo15Pipeline"})
    )
    assert result is not None
    assert result.default_task == "text_to_video"


def test_hunyuan_video1_5_does_not_claim_other_pipelines_or_standalone_components():
    for pipeline in (
        "HunyuanImagePipeline",
        "HunyuanDiTPipeline",
        "HunyuanVideoPipeline",
        "HunyuanVideo15ImageToVideoPipeline",
    ):
        assert describe(ModelMetadata(config={}, model_index={"_class_name": pipeline})) is None
    assert (
        describe(
            ModelMetadata(
                config={"_class_name": "HunyuanVideo15Transformer3DModel"}, model_index={}
            )
        )
        is None
    )
