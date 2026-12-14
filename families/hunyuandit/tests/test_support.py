# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.hunyuandit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_hunyuan_dit_pipeline_support():
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "HunyuanDiTPipeline"}))
    assert support is not None
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"


def test_bare_transformer_and_other_pipelines_do_not_match():
    assert (
        describe(ModelMetadata(config={"_class_name": "HunyuanDiT2DModel"}, model_index={})) is None
    )
    for name in ("HunyuanDiTPAGPipeline", "HunyuanDiTControlNetPipeline", "HunyuanImagePipeline"):
        assert describe(ModelMetadata(config={}, model_index={"_class_name": name})) is None
