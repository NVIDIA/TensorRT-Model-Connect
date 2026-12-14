# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.colqwen2.model import build
from families.colqwen2.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "FP32"),
        ({"image_width": 448}, "224x224"),
        ({"max_sequence_length": 64}, "128-token"),
    ):
        args = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="colqwen2",
            task="multi_vector_retrieval",
            precision="fp32",
        )
        args.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**args), None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing vlm"):
        Graph(None, {}).weight("vlm.language_model.embed_tokens.weight")
