# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize(
    ("model_type", "architecture", "expected"),
    [
        ("maskformer", "MaskFormerForInstanceSegmentation", True),
        ("maskformer", "MaskFormerModel", False),
        ("mask2former", "Mask2FormerForUniversalSegmentation", False),
        ("oneformer", "OneFormerForUniversalSegmentation", False),
    ],
)
def test_checkpoint_ownership(model_type, architecture, expected):
    from families.maskformer.support import describe

    support = describe(
        ModelMetadata(
            config={"model_type": model_type, "architectures": [architecture]},
            model_index={},
        )
    )
    assert (support is not None) is expected
    if expected:
        assert support.tasks == ("image_to_semantic_segmentation",)
        assert support.default_task == "image_to_semantic_segmentation"
        assert support.default_precision == "fp32"
