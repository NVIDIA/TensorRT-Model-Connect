# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tensorrt_model_connect.model_support import ModelMetadata

from families.dab_detr.support import describe, supports_config


@pytest.fixture
def detector_config():
    return {
        "model_type": "dab-detr",
        "architectures": ["DabDetrForObjectDetection"],
        "use_timm_backbone": True,
        "backbone": "resnet50",
        "backbone_kwargs": {"in_chans": 3, "out_indices": [1, 2, 3, 4]},
        "activation_function": "prelu",
        "hidden_size": 256,
        "query_dim": 4,
        "num_patterns": 0,
    }


def test_dab_detr_checkpoint_routes_only_to_image_to_boxes(detector_config):
    support = describe(ModelMetadata(detector_config, {}))
    assert support is not None
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == "image_to_boxes"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model_type", "conditional_detr"),
        ("query_dim", 2),
        ("num_patterns", 3),
        ("keep_query_pos", True),
        ("normalize_before", True),
        ("dilation", True),
        ("activation_function", "relu"),
    ],
)
def test_unsupported_architecture_modes_do_not_route(detector_config, key, value):
    assert not supports_config({**detector_config, key: value})
