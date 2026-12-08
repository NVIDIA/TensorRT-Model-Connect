# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Document layout detection parity check for PP-DocLayoutV3 qualification."""

from __future__ import annotations

from typing import Any, Mapping


def _extract(observation: Mapping[str, Any] | None) -> list[tuple[int, float, tuple[float, float, float, float]]] | None:
    if not isinstance(observation, Mapping):
        return None
    boxes = observation.get("boxes")
    scores = observation.get("scores")
    class_ids = observation.get("class_ids")
    if not isinstance(boxes, list) or not isinstance(scores, list) or not isinstance(class_ids, list):
        return None
    if len(boxes) != 4 * len(scores) or len(class_ids) != len(scores):
        return None
    return [
        (int(class_ids[i]), float(scores[i]),
         (float(boxes[4 * i]), float(boxes[4 * i + 1]), float(boxes[4 * i + 2]), float(boxes[4 * i + 3])))
        for i in range(len(scores))
    ]


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def check_layout_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    cand = _extract(candidate)
    ref = _extract(native)
    if cand is None or ref is None:
        return None, "missing detection fields"
    min_iou = float(gate.get("min_iou", 0.90))
    max_score_diff = float(gate.get("max_score_diff", 0.05))
    if len(cand) != len(ref):
        return False, f"detection count {len(cand)} != native {len(ref)}"
    used: set[int] = set()
    worst_iou, worst_diff = 1.0, 0.0
    for cls, score, box in ref:
        best_idx, best_iou = -1, -1.0
        for idx, (c_cls, _, c_box) in enumerate(cand):
            if idx in used or c_cls != cls:
                continue
            iou = _iou(box, c_box)
            if iou > best_iou:
                best_idx, best_iou = idx, iou
        if best_idx < 0:
            return False, f"unmatched class {cls} detection"
        used.add(best_idx)
        diff = abs(cand[best_idx][1] - score)
        worst_iou = min(worst_iou, best_iou)
        worst_diff = max(worst_diff, diff)
        if best_iou < min_iou or diff > max_score_diff:
            return False, f"IoU={best_iou:.3f} (min {min_iou}), score_diff={diff:.4f} (max {max_score_diff})"
    return True, f"matched {len(ref)} boxes (min_iou={worst_iou:.3f}, max_score_diff={worst_diff:.4f})"
