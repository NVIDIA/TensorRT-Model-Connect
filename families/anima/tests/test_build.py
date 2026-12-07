# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.anima.model import build


def test_dynamic_cache_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "image.bundle",
        "anima",
        "image_generation",
        "fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request, None)


def test_image_profile_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "image.bundle", "anima", "image_generation", "fp32", image_width=128
    )
    with pytest.raises(ValueError, match="64x64"):
        build(request, None)
