# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.idefics2.model import build
from families.idefics2.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "int8"}, "fp32, fp16 or bf16"),
        ({"image_width": 980}, "378x378"),
        ({"max_sequence_length": 64}, "512-token"),
    ):
        kwargs = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="idefics2",
            task="vision_language_generation",
            precision="fp32",
        )
        kwargs.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**kwargs), None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing model.text_model"):
        Graph(None, {}).weight("model.text_model.embed_tokens.weight")
