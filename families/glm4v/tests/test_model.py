# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.glm4v.model import build
from families.glm4v.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "FP32"),
        ({"image_width": 336}, "224x224"),
        ({"max_sequence_length": 64}, "256-token"),
    ):
        kwargs = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="glm4v",
            task="vision_language_generation",
            precision="fp32",
        )
        kwargs.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**kwargs), None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing model.language_model"):
        Graph(None, {}).weight("model.language_model.embed_tokens.weight")
