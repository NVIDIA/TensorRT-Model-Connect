# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SAM-HQ spatial-feature parity validator."""

from __future__ import annotations

import numpy as np

from families.sam_hq.reference.validation import check_sam_hq_spatial_features


def _make_maps(offset: float = 0.0, stride_x: int = 16) -> dict:
    rng = np.random.default_rng(11)
    return {
        "maps": [
            {"name": "image_embeddings", "shape": [4, 2, 2], "stride_y": 16, "stride_x": 16,
             "values": (rng.standard_normal(16).astype(np.float32) + offset).tolist()},
            {"name": "early_features", "shape": [8, 2, 2], "stride_y": 16, "stride_x": stride_x,
             "values": (rng.standard_normal(32).astype(np.float32) + offset).tolist()},
        ]
    }


def test_sam_hq_validator_checks_both_maps_strides_and_tolerances():
    gate = {"expected_maps": ["image_embeddings", "early_features"], "atol": 1e-3, "rtol": 1e-4}
    ref = _make_maps(0.0)
    assert check_sam_hq_spatial_features(_make_maps(1e-4), ref, gate)[0] is True
    assert check_sam_hq_spatial_features(_make_maps(5e-2), ref, gate)[0] is False
    assert check_sam_hq_spatial_features(_make_maps(0.0, stride_x=32), ref, gate)[0] is False
    assert check_sam_hq_spatial_features({"maps": ref["maps"][:1]}, ref, gate)[0] is False
    assert check_sam_hq_spatial_features({}, ref, gate)[0] is None
