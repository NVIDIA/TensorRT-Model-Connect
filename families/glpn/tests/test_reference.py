# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the GLPN spatial-feature parity validator."""

from __future__ import annotations

import numpy as np

from families.glpn.reference.validation import check_glpn_spatial_features


def _make_maps(offset: float = 0.0, stride_override: dict[int, int] | None = None) -> dict:
    rng = np.random.default_rng(7)
    maps = []
    for i, (c, stride) in enumerate(((64, 4), (128, 8), (320, 16), (512, 32)), start=1):
        arr = rng.standard_normal((c, 2, 2)).astype(np.float32) + offset
        sx = (stride_override or {}).get(i, stride)
        maps.append({
            "name": f"stage_{i}", "shape": [c, 2, 2], "stride_y": stride, "stride_x": sx,
            "values": arr.reshape(-1).tolist(),
        })
    return {"maps": maps}


def test_glpn_validator_passes_close_maps_and_rejects_drift_stride_or_missing_stage():
    gate = {"expected_maps": ["stage_1", "stage_2", "stage_3", "stage_4"], "max_abs_error": 5e-4, "max_relative_l2": 1e-4}
    ref = _make_maps(0.0)
    assert check_glpn_spatial_features(_make_maps(1e-5), ref, gate)[0] is True
    assert check_glpn_spatial_features(_make_maps(1e-2), ref, gate)[0] is False
    assert check_glpn_spatial_features(_make_maps(0.0, {2: 16}), ref, gate)[0] is False
    assert check_glpn_spatial_features({"maps": ref["maps"][:3]}, ref, gate)[0] is False
    assert check_glpn_spatial_features({}, ref, gate)[0] is None
