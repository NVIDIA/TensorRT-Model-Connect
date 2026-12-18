# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial feature-map parity validator for GLPN qualification."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def check_glpn_spatial_features(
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
    expected_names = list(gate.get("expected_maps") or ["stage_1", "stage_2", "stage_3", "stage_4"])
    ref_by_name = {m.get("name"): m for m in ref_maps if isinstance(m, Mapping)}
    cand_by_name = {m.get("name"): m for m in cand_maps if isinstance(m, Mapping)}
    if list(ref_by_name) != expected_names:
        return None, f"native map names {list(ref_by_name)} != {expected_names}"
    if list(cand_by_name) != expected_names:
        return False, f"candidate map names {list(cand_by_name)} != {expected_names}"
    max_abs_limit = float(gate.get("max_abs_error", 2e-4))
    max_rel_limit = float(gate.get("max_relative_l2", 3e-5))
    worst_abs = 0.0
    worst_rel = 0.0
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
        actual = np.asarray(cm.get("values"), dtype=np.float64)
        expected = np.asarray(rm.get("values"), dtype=np.float64)
        if actual.shape != expected.shape or actual.size == 0:
            return False, f"{name} value count {actual.size} != {expected.size}"
        if not np.isfinite(expected).all():
            return None, f"native {name} non-finite"
        if not np.isfinite(actual).all():
            return False, f"candidate {name} non-finite"
        norm = float(np.linalg.norm(expected))
        if norm <= 0.0:
            return None, f"native {name} zero norm"
        diff = actual - expected
        worst_abs = max(worst_abs, float(np.max(np.abs(diff))))
        worst_rel = max(worst_rel, float(np.linalg.norm(diff) / norm))
    ok = worst_abs <= max_abs_limit and worst_rel <= max_rel_limit
    return ok, f"max_abs {worst_abs:.6g} (max {max_abs_limit}), max_rel_l2 {worst_rel:.6g} (max {max_rel_limit})"
