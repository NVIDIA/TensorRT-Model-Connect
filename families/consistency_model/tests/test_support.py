# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.consistency_model.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_class_conditioned_images_have_a_meaningful_default():
    support = describe(
        ModelMetadata(config={}, model_index={"_class_name": "ConsistencyModelPipeline"})
    )
    assert support.tasks == ("class_id_to_image",)
    assert support.default_task == "class_id_to_image"
    assert support.default_precision == "fp16"


def test_other_image_pipelines_are_not_claimed():
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "DDPMPipeline"})) is None
