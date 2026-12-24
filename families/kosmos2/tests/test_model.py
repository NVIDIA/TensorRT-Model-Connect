# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.kosmos2.model import build
from families.kosmos2.graph import Graph


def test_rejects_unsupported_precision_and_image_profile(tmp_path):
    with pytest.raises(ValueError, match="fp16 and FP32"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "model.bundle", "kosmos2", "vision_language_generation", "bf16"
            ),
            None,
        )
    with pytest.raises(ValueError, match="224x224"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "model.bundle",
                "kosmos2",
                "vision_language_generation",
                "fp32",
                image_width=448,
            ),
            None,
        )


def test_missing_checkpoint_tensor_is_not_initialized():
    with pytest.raises(ValueError, match="missing text_model"):
        Graph(None, {}).weight("text_model.model.embed_tokens.weight")
