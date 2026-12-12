# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SuperPoint spatial-feature parity validator."""

from __future__ import annotations

import numpy as np

from families.superpoint.reference.validation import check_superpoint_spatial_features


def _make_maps(offset: float = 0.0, desc_stride_x: int = 8) -> dict:
    rng = np.random.default_rng(13)
    return {
        "maps": [
            {"name": "score_map", "shape": [1, 4, 4], "stride_y": 1, "stride_x": 1,
             "values": (rng.random(16).astype(np.float32) + offset).tolist()},
            {"name": "descriptors", "shape": [8, 2, 2], "stride_y": 8, "stride_x": desc_stride_x,
             "values": (rng.standard_normal(32).astype(np.float32) + offset).tolist()},
        ]
    }


def test_superpoint_validator_checks_both_maps_strides_and_tolerances():
    gate = {"expected_maps": ["score_map", "descriptors"], "atol": 1e-3, "rtol": 1e-4}
    ref = _make_maps(0.0)
    assert check_superpoint_spatial_features(_make_maps(1e-4), ref, gate)[0] is True
    assert check_superpoint_spatial_features(_make_maps(5e-2), ref, gate)[0] is False
    assert check_superpoint_spatial_features(_make_maps(0.0, desc_stride_x=16), ref, gate)[0] is False
    assert check_superpoint_spatial_features({"maps": ref["maps"][:1]}, ref, gate)[0] is False
    assert check_superpoint_spatial_features({}, ref, gate)[0] is None
