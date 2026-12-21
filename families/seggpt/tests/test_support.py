# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.seggpt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_checkpoint_identity_and_default_task():
    metadata = ModelMetadata(
        config={"model_type": "seggpt", "architectures": ["SegGptForImageSegmentation"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.tasks == ("image_mask_exemplar_to_semantic_segmentation",)
    assert support.default_task == "image_mask_exemplar_to_semantic_segmentation"
    assert support.default_precision == "fp32"


def test_encoder_only_checkpoint_is_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "seggpt", "architectures": ["SegGptModel"]},
        model_index={},
    )
    assert describe(metadata) is None
