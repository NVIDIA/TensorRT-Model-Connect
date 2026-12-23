# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.longcat_image.model import _optimization_level


def test_only_the_denoiser_builds_at_optimization_level_3():
    assert _optimization_level("denoiser") == 3
    for name in ("vision", "text", "encoder", "decoder"):
        assert _optimization_level(name) == 1
