# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.depth_pro.tests.test_e2e import _compare


def test_focal_rounding_uses_its_numeric_bound(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    depth = np.asarray([[1, 2], [3, 4]], dtype=np.float32)
    points = np.stack((np.zeros_like(depth), np.zeros_like(depth), depth), axis=-1)
    intrinsics = np.array([[0.7, 0, 0.5], [0, 0.9, 0.5], [0, 0, 1]])
    native_k = intrinsics.copy()
    native_k[1, 1] += 5e-7
    native_k[0, 0] += 5e-7
    mask = np.ones(depth.shape, dtype=np.uint8)
    _compare((depth, points, native_k, mask), (depth, points, intrinsics), tmp_path)

    native_k[1, 2] += 5e-7
    with pytest.raises(AssertionError):
        _compare((depth, points, native_k, mask), (depth, points, intrinsics), tmp_path)
