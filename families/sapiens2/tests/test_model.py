# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.sapiens2.model import Graph, build


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="fp16 or FP32"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "test.bundle", "sapiens2", "keypoint_detection", "bf16"
            ),
            None,
        )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "sapiens2",
                "keypoint_detection",
                "fp32",
                dynamic_kv_cache=True,
            ),
            None,
        )
    with pytest.raises(ValueError, match="1024x768"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "sapiens2",
                "keypoint_detection",
                "fp32",
                image_height=512,
            ),
            None,
        )


def test_missing_weights_are_rejected():
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        Graph(None, {}, {}).weight("model.embeddings.cls_token")
