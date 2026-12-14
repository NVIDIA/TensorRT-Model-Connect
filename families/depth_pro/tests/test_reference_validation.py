# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Depth Pro qualification geometry parity checking."""

import numpy as np

from families.depth_pro.reference.validation import check_depth_pro_geometry


def _write_side(tmp_path, prefix, depth, mask, points, fx):
    dpath = tmp_path / f"{prefix}.depth.f32"
    mpath = tmp_path / f"{prefix}.mask.u8"
    ppath = tmp_path / f"{prefix}.points.f32"
    depth.astype("<f4").tofile(dpath)
    mask.astype(np.uint8).tofile(mpath)
    points.astype("<f4").tofile(ppath)
    return {
        "height": depth.shape[0],
        "width": depth.shape[1],
        "depth_artifact": str(dpath),
        "valid_mask_artifact": str(mpath),
        "points_artifact": str(ppath),
        "normalized_intrinsics": [[fx, 0.0, 0.5], [0.0, fx, 0.5], [0.0, 0.0, 1.0]],
    }


def test_depth_pro_geometry_parity_checks_points_and_focal(tmp_path):
    depth = np.full((4, 4), 2.0, dtype=np.float32)
    mask = np.ones((4, 4), dtype=np.uint8)
    points = np.stack([np.ones((4, 4)), np.ones((4, 4)), depth], axis=-1).astype(np.float32)
    ref = _write_side(tmp_path, "ref", depth, mask, points, 0.8)
    good = _write_side(tmp_path, "good", depth, mask, points, 0.805)
    bad_focal = _write_side(tmp_path, "bad_focal", depth, mask, points, 0.95)
    bad_points = _write_side(tmp_path, "bad_pts", depth, mask, points * 1.5, 0.8)

    assert check_depth_pro_geometry(good, ref, {})[0] is True
    assert check_depth_pro_geometry(bad_focal, ref, {})[0] is False
    assert check_depth_pro_geometry(bad_points, ref, {})[0] is False
