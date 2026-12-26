# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.pe_audio_video.model import build


def test_dynamic_cache_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "features.bundle",
        "pe_audio_video",
        "audio_video_text_embedding",
        "fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request, None)


def test_frame_profile_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "features.bundle",
        "pe_audio_video",
        "audio_video_text_embedding",
        "fp32",
        video_num_frames=3,
    )
    with pytest.raises(ValueError, match="two ordered"):
        build(request, None)


def test_other_precisions_are_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "features.bundle",
        "pe_audio_video",
        "audio_video_text_embedding",
        "bf16",
    )
    with pytest.raises(ValueError, match="FP16 or FP32"):
        build(request, None)
