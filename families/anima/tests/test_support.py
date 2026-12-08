# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.anima.support import describe


def test_anima_owner():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "AnimaModularPipeline"})
    family, support = resolve_family(metadata)
    assert family == "anima" and support.default_task == "image_generation"
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "OtherPipeline"})) is None
