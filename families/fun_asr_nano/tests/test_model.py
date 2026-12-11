# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.fun_asr_nano.model import Graph, build


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="FP32"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "test.bundle", "fun_asr_nano", "speech_transcription", "fp16"
            ),
            None,
        )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "fun_asr_nano",
                "speech_transcription",
                "fp32",
                dynamic_kv_cache=True,
            ),
            None,
        )
    with pytest.raises(ValueError, match="512 text"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "fun_asr_nano",
                "speech_transcription",
                "fp32",
                max_sequence_length=256,
            ),
            None,
        )


def test_missing_weights_are_rejected():
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        Graph(None, {}, {}).weight("model.language_model.embed_tokens.weight")
