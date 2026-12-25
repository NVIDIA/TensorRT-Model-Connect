# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.ldm_text2im.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_bert_conditioned_ldm_has_its_own_text_to_image_owner():
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "LDMTextToImagePipeline"}))
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "fp16"


def test_clip_conditioned_pipelines_are_not_claimed():
    for pipeline in ("StableDiffusionPipeline", "StableDiffusionXLPipeline", "PixArtAlphaPipeline"):
        assert describe(ModelMetadata(config={}, model_index={"_class_name": pipeline})) is None
