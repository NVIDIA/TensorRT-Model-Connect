# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.videomt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_declares_fp16_default_single_frame_semantic_segmentation():
    metadata = ModelMetadata(
        config={"model_type": "videomt", "architectures": ["VideomtForUniversalSegmentation"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("image_to_semantic_segmentation",)
    assert support.default_task == "image_to_semantic_segmentation"
    assert support.default_precision == "fp16"


def test_dinov3_architecture_is_not_claimed():
    for model_type in ("videomt", "videomt_dinov3"):
        metadata = ModelMetadata(
            config={
                "model_type": model_type,
                "architectures": ["VideomtDinov3ForUniversalSegmentation"],
            },
            model_index={},
        )
        assert describe(metadata) is None
