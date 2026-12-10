# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.zoedepth.model import build, Graph


def test_rejects_unsupported_precision_and_image_profile(tmp_path):
    with pytest.raises(ValueError, match="FP32"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "model.bundle", "zoedepth", "monocular_depth", "fp16"
            ),
            None,
        )
    with pytest.raises(ValueError, match="384x512"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "model.bundle",
                "zoedepth",
                "monocular_depth",
                "fp32",
                image_height=512,
            ),
            None,
        )


def test_missing_checkpoint_weights_cannot_be_initialized():
    with pytest.raises(ValueError, match="missing backbone"):
        Graph(None, {}).weight("backbone.embeddings.cls_token")
