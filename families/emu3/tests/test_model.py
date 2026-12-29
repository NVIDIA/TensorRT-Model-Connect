# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.emu3.model import build
from families.emu3.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "bf16 or FP32"),
        ({"image_width": 980}, "512x512"),
        ({"max_sequence_length": 64}, "4480-token"),
    ):
        kwargs = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="emu3",
            task="images_text_to_text",
            precision="fp32",
        )
        kwargs.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**kwargs), None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing model.text_model"):
        Graph(None, {}).weight("model.text_model.embed_tokens.weight")
