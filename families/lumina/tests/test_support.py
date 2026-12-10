# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.lumina.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize("name", ["LuminaText2ImgPipeline", "LuminaPipeline"])
def test_lumina_pipeline_owns_text_to_image(name):
    support = describe(ModelMetadata(config={}, model_index={"_class_name": name}))
    assert support is not None
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"


@pytest.mark.parametrize("name", ["Lumina2Pipeline", "LuminaNextDiT2DModel"])
def test_other_architectures_are_unclaimed(name):
    assert describe(ModelMetadata(config={}, model_index={"_class_name": name})) is None
