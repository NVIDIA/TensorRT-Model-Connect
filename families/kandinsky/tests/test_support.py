# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.kandinsky.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_decoder_routes_to_text_to_image():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "KandinskyPipeline"})
    result = describe(metadata)
    assert result is not None
    assert result.tasks == ("text_to_image",)
    assert result.default_task == "text_to_image"
    assert result.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in result.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


@pytest.mark.parametrize(
    "name",
    ("KandinskyPriorPipeline", "KandinskyInpaintPipeline", "KandinskyV22Pipeline"),
)
def test_other_pipeline_classes_do_not_route_to_decoder(name):
    assert describe(ModelMetadata(config={}, model_index={"_class_name": name})) is None
