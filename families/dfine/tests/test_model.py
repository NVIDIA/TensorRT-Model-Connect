# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.dfine.model import build
from families.dfine.graph import Graph


def test_rejects_unsupported_precision_and_profile(tmp_path):
    with pytest.raises(ValueError, match="FP32"):
        build(
            BuildRequest(tmp_path, tmp_path / "model.bundle", "dfine", "object_detection", "fp16"),
            None,
        )
    with pytest.raises(ValueError, match="640x640"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "model.bundle",
                "dfine",
                "object_detection",
                "fp32",
                image_height=320,
            ),
            None,
        )


def test_missing_checkpoint_tensor_cannot_become_initialized():
    with pytest.raises(ValueError, match="missing model"):
        Graph(None, {}).weight("model.decoder.reg_scale")
