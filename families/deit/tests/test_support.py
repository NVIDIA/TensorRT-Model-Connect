# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.deit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_distilled_deit_exposes_class_scores():
    metadata = ModelMetadata(
        config={
            "model_type": "deit",
            "architectures": ["DeiTForImageClassificationWithTeacher"],
        },
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


def test_unsupported_deit_heads_are_not_claimed():
    for architecture in ("DeiTForImageClassification", "DeiTForMaskedImageModeling", "DeiTModel"):
        metadata = ModelMetadata(
            config={"model_type": "deit", "architectures": [architecture]}, model_index={}
        )
        assert describe(metadata) is None
