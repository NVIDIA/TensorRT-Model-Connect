# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.encodec.model import build, Graph


def test_rejects_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "FP32"),
        ({"max_sequence_length": 512}, "text, image"),
    ):
        values = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="encodec",
            task="audio_codec",
            precision="fp32",
        )
        values.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**values), None)


def test_missing_weight_is_not_initialized():
    with pytest.raises(ValueError, match="missing encoder"):
        Graph(None, {}, None, 6400, 2, False).weight("encoder.conv1.weight")
