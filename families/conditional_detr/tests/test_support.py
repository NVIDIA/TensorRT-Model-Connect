# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.conditional_detr.support import describe

_CONFIG = {
    "model_type": "conditional_detr",
    "architectures": ["ConditionalDetrForObjectDetection"],
    "use_timm_backbone": True,
    "backbone": "resnet50",
    "position_embedding_type": "sine",
}


def test_default_task_and_precision():
    support = describe(ModelMetadata(_CONFIG, {}))
    assert support is not None
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == "image_to_boxes"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


def test_other_backbone_or_task_is_not_claimed():
    assert describe(ModelMetadata({**_CONFIG, "use_timm_backbone": False}, {})) is None
    config = {**_CONFIG, "architectures": ["ConditionalDetrForSegmentation"]}
    assert describe(ModelMetadata(config, {})) is None
