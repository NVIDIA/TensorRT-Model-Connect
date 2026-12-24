# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata
from families.data2vec_vision.config import relative_position_index
from families.data2vec_vision.support import describe


def test_support_rejects_classifier_and_other_vision_families():
    metadata = ModelMetadata(
        {"model_type": "data2vec-vision", "architectures": ["Data2VecVisionModel"]}, {}
    )
    assert describe(metadata).default_task == "image_to_token_features"
    assert (
        describe(
            replace(
                metadata,
                config={
                    "model_type": "data2vec-vision",
                    "architectures": ["Data2VecVisionForImageClassification"],
                },
            )
        )
        is None
    )
    assert (
        describe(
            replace(
                metadata, config={"model_type": "vit", "architectures": ["Data2VecVisionModel"]}
            )
        )
        is None
    )


def test_relative_index_preserves_direction_and_all_three_class_relations():
    index = relative_position_index(2)
    np.testing.assert_array_equal(
        index,
        [[11, 9, 9, 9, 9], [10, 4, 3, 1, 0], [10, 5, 4, 2, 1], [10, 7, 6, 4, 3], [10, 8, 7, 5, 4]],
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_class_scores"},
        {"quantization": "fp8"},
        {"precision": "fp16", "quantization": "nvfp4"},
        {"max_batch_size": 2},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 32},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    from families.data2vec_vision.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "data2vec_vision", "image_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
