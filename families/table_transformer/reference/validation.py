# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversion-parity check for Table Transformer 6-class structure detections."""

from __future__ import annotations

from typing import Any, Mapping


def _iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_l = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_r = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_l + area_r - inter
    return inter / union if union > 0.0 else 0.0


def _detections(side: Mapping[str, Any] | None) -> list[tuple[int, float, list[float]]] | None:
    if not side or "boxes" not in side or "scores" not in side or "class_ids" not in side:
        return None
    boxes, scores, classes = side["boxes"], side["scores"], side["class_ids"]
    if len(boxes) != len(scores) * 4 or len(classes) != len(scores):
        return None
    return [
        (int(classes[i]), float(scores[i]), [float(v) for v in boxes[i * 4 : i * 4 + 4]])
        for i in range(len(scores))
    ]


def check_detection_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Match detected table-structure boxes by class, IoU, and score tolerance."""
    mine, theirs = _detections(candidate), _detections(native)
    if mine is None or theirs is None:
        return None, "missing detection output"
    if not mine and not theirs:
        return True, "0 detections on both sides"
    min_iou = float(gate.get("min_iou", 0.90))
    max_score_diff = float(gate.get("max_score_diff", 0.05))
    if len(mine) != len(theirs):
        return False, f"{len(mine)} detections vs {len(theirs)} native"
    used: set[int] = set()
    worst_iou, worst_score = 1.0, 0.0
    for cls_ref, score_ref, box_ref in theirs:
        best_idx, best_iou = -1, -1.0
        for idx, (cls_cand, score_cand, box_cand) in enumerate(mine):
            if idx in used or cls_cand != cls_ref:
                continue
            overlap = _iou(box_cand, box_ref)
            if overlap > best_iou:
                best_idx, best_iou = idx, overlap
        if best_idx < 0:
            return False, f"unmatched native class {cls_ref}"
        used.add(best_idx)
        score_diff = abs(mine[best_idx][1] - score_ref)
        worst_iou = min(worst_iou, best_iou)
        worst_score = max(worst_score, score_diff)
    ok = worst_iou >= min_iou and worst_score <= max_score_diff
    return ok, f"worst IoU {worst_iou:.4f} (min {min_iou}), max score diff {worst_score:.4f} (max {max_score_diff})"
