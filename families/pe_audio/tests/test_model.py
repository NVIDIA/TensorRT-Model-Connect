# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.pe_audio.model import Graph, build


def test_profile_rejections(tmp_path):
    with pytest.raises(ValueError, match="FP16 or FP32"):
        build(
            BuildRequest(tmp_path, tmp_path / "test.bundle", "pe_audio", "audio_features", "bf16"),
            None,
        )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "pe_audio",
                "audio_features",
                "fp32",
                dynamic_kv_cache=True,
            ),
            None,
        )
    with pytest.raises(NotImplementedError, match="image_height"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "pe_audio",
                "audio_features",
                "fp32",
                image_height=224,
            ),
            None,
        )


def test_missing_weights_are_rejected():
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        Graph(None, {"audio_config": {}}, {}).weight("audio_encoder.output.weight")
