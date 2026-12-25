# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.easyanimate.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_text_conditioned_images_have_a_meaningful_default():
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "EasyAnimatePipeline"}))
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "bf16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("bf16", None),
        ("fp32", None),
        ("bf16", "fp8"),
        ("bf16", "nvfp4"),
    ]


def test_other_image_pipelines_are_not_claimed():
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "DDPMPipeline"})) is None
