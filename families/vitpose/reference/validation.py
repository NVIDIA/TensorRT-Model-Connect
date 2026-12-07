# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversion-parity check for ViTPose 2D body keypoints."""

from __future__ import annotations

import math
from typing import Any, Mapping


def _keypoints(side: Mapping[str, Any] | None) -> dict[str, tuple[float, float, float]] | None:
    if not side or "points" not in side or "scores" not in side or "labels" not in side:
        return None
    pts, scores, labels = side["points"], side["scores"], side["labels"]
    if len(pts) != len(labels) * 2 or len(scores) != len(labels):
        return None
    return {
        str(labels[i]): (float(pts[i * 2]), float(pts[i * 2 + 1]), float(scores[i]))
        for i in range(len(labels))
    }


def check_keypoint_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Verify matching keypoint labels, pixel coordinates, and confidence scores."""
    mine, theirs = _keypoints(candidate), _keypoints(native)
    if mine is None or theirs is None:
        return None, "missing keypoint output"
    if set(mine) != set(theirs):
        return False, f"keypoint labels differ ({len(mine)} vs {len(theirs)})"
    if not mine:
        return True, "0 keypoints on both sides"
    max_px = float(gate.get("max_pixel_error", 2.0))
    max_score = float(gate.get("max_score_error", 0.02))
    worst_px, worst_score = 0.0, 0.0
    for name, (rx, ry, rs) in theirs.items():
        cx, cy, cs = mine[name]
        if not all(math.isfinite(v) for v in (cx, cy, cs, rx, ry, rs)):
            return False, f"non-finite keypoint {name}"
        worst_px = max(worst_px, math.hypot(cx - rx, cy - ry))
        worst_score = max(worst_score, abs(cs - rs))
    ok = worst_px <= max_px and worst_score <= max_score
    return ok, f"max pixel error {worst_px:.3f} (max {max_px}), max score error {worst_score:.4f} (max {max_score})"
