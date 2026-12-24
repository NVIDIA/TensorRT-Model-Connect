# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.donut.support import describe


def metadata(model_type, architecture):
    return ModelMetadata({"model_type": model_type, "architectures": [architecture]}, {})


def test_support_is_specific_to_the_classification_head():
    matched = describe(metadata("donut-swin", "DonutForImageClassification"))
    assert matched.tasks == ("image_to_class_scores",)
    assert matched.default_task == "image_to_class_scores"
    assert matched.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in matched.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]
    assert describe(metadata("donut-swin", "DonutSwinModel")) is None
    assert describe(metadata("vision-encoder-decoder", "VisionEncoderDecoderModel")) is None
    assert describe(metadata("swin", "DonutForImageClassification")) is None
