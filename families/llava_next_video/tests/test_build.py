# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.llava_next_video.model import build


def test_dynamic_cache_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "video.bundle",
        "llava_next_video",
        "video_language_generation",
        "fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request, None)


def test_frame_count_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "video.bundle",
        "llava_next_video",
        "video_language_generation",
        "fp32",
        video_num_frames=3,
    )
    with pytest.raises(ValueError, match="two ordered frames"):
        build(request, None)
