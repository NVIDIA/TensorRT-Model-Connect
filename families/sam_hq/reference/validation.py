# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial feature-map parity validator for SAM-HQ qualification."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def check_sam_hq_spatial_features(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    cand_maps = candidate.get("maps")
    ref_maps = native.get("maps")
    if not isinstance(ref_maps, list) or not ref_maps:
        return None, "native missing spatial maps"
    if not isinstance(cand_maps, list) or not cand_maps:
        return None, "candidate missing spatial maps"
    expected_names = list(gate.get("expected_maps") or ["image_embeddings", "early_features"])
    ref_by_name = {m.get("name"): m for m in ref_maps if isinstance(m, Mapping)}
    cand_by_name = {m.get("name"): m for m in cand_maps if isinstance(m, Mapping)}
    if list(ref_by_name) != expected_names:
        return None, f"native map names {list(ref_by_name)} != {expected_names}"
    if list(cand_by_name) != expected_names:
        return False, f"candidate map names {list(cand_by_name)} != {expected_names}"
    atol = float(gate.get("atol", 0.001))
    rtol = float(gate.get("rtol", 0.0001))
    worst_abs = 0.0
    all_ok = True
    for name in expected_names:
        cm, rm = cand_by_name[name], ref_by_name[name]
        if list(cm.get("shape") or []) != list(rm.get("shape") or []):
            return False, f"{name} shape {cm.get('shape')} != {rm.get('shape')}"
        if (cm.get("stride_y"), cm.get("stride_x")) != (rm.get("stride_y"), rm.get("stride_x")):
            return (
                False,
                f"{name} stride ({cm.get('stride_y')}, {cm.get('stride_x')}) != "
                f"({rm.get('stride_y')}, {rm.get('stride_x')})",
            )
        actual = np.asarray(cm.get("values"), dtype=np.float32)
        expected = np.asarray(rm.get("values"), dtype=np.float32)
        if actual.shape != expected.shape or actual.size == 0:
            return False, f"{name} value count {actual.size} != {expected.size}"
        if not np.isfinite(expected).all():
            return None, f"native {name} non-finite"
        if not np.isfinite(actual).all():
            return False, f"candidate {name} non-finite"
        worst_abs = max(worst_abs, float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))))
        if not np.allclose(actual, expected, rtol=rtol, atol=atol):
            all_ok = False
    return all_ok, f"max_abs {worst_abs:.6g} (atol {atol}, rtol {rtol})"
