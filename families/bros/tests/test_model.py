# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.bros.model import Graph, build, validate_config


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="FP32"):
        build(
            BuildRequest(tmp_path, tmp_path / "test.bundle", "bros", "document_encoding", "fp16"),
            None,
        )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "bros",
                "document_encoding",
                "fp32",
                dynamic_kv_cache=True,
            ),
            None,
        )
    with pytest.raises(ValueError, match="128-token"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "bros",
                "document_encoding",
                "fp32",
                max_sequence_length=512,
            ),
            None,
        )


def test_no_missing_or_unsupported_geometry():
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        Graph(None, {}, {}).weight("embeddings.word_embeddings.weight")
    with pytest.raises(ValueError, match="eight coordinates"):
        validate_config(dict(model_type="bros", dim_bbox=4))
