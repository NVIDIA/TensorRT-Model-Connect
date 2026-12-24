# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Order-independent bipartite detection parity check (class, IoU, and score tolerance)."""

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
        (
            int(class_ids[i]),
            float(scores[i]),
            (float(boxes[4 * i]), float(boxes[4 * i + 1]), float(boxes[4 * i + 2]), float(boxes[4 * i + 3])),
        )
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


def check_box_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    cand = _extract(candidate)
    ref = _extract(native)
    if cand is None or ref is None:
        return None, "missing detection fields"
    if len(cand) != len(ref):
        return False, f"detection count {len(cand)} != native {len(ref)}"
    if not ref:
        return True, "matched 0 boxes"
    min_iou = float(gate.get("min_iou", 0.90))
    max_score_diff = float(gate.get("max_score_diff", 0.02))

    # Build compatibility graph (edges satisfy class equality, min_iou, and max_score_diff).
    adj: list[list[int]] = []
    for r_cls, r_score, r_box in ref:
        edges = []
        for idx, (c_cls, c_score, c_box) in enumerate(cand):
            if c_cls == r_cls and abs(c_score - r_score) <= max_score_diff and _iou(r_box, c_box) >= min_iou:
                edges.append(idx)
        adj.append(edges)

    match_cand: dict[int, int] = {}

    def _augment(r_idx: int, seen: set[int]) -> bool:
        for c_idx in adj[r_idx]:
            if c_idx in seen:
                continue
            seen.add(c_idx)
            if c_idx not in match_cand or _augment(match_cand[c_idx], seen):
                match_cand[c_idx] = r_idx
                return True
        return False

    for r_idx in range(len(ref)):
        if not _augment(r_idx, set()):
            return False, f"no valid box match satisfying IoU>={min_iou} and score_diff<={max_score_diff}"
    return True, f"matched {len(ref)} boxes (IoU>={min_iou}, score_diff<={max_score_diff})"
