# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.granite_speech_plus.model import build
from families.granite_speech_plus.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "bf16 and fp32"),
        ({"image_width": 224}, "image_width"),
        ({"max_sequence_length": 64}, "256-token"),
    ):
        args = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="granite_speech_plus",
            task="speech_transcription",
            precision="fp32",
        )
        args.update(extra)
        with pytest.raises((ValueError, NotImplementedError), match=message):
            build(BuildRequest(**args), None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing model.encoder"):
        Graph(None, {}).weight("model.encoder.input_linear.weight")
