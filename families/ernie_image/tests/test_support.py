# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.ernie_image.support import describe


def test_pipeline_owner():
    family, support = resolve_family(
        ModelMetadata(config={}, model_index={"_class_name": "ErnieImagePipeline"})
    )
    assert family == "ernie_image" and support.default_task == "image_generation"
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "DDPMPipeline"})) is None
