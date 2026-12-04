# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Depth Pro metric geometry parity check: depth, valid mask, 3D points, and normalized focal length."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


def _focal_fx(side: Mapping[str, Any]) -> float | None:
    intrinsics = side.get("normalized_intrinsics")
    if not isinstance(intrinsics, list) or not intrinsics or not isinstance(intrinsics[0], list) or not intrinsics[0]:
        return None
    val = float(intrinsics[0][0])
    return val if math.isfinite(val) and val > 0.0 else None


def check_depth_pro_geometry(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    candidate, native = candidate or {}, native or {}
    shapes = [(int(side.get("height") or 0), int(side.get("width") or 0)) for side in (candidate, native)]
    if not all(shapes[0]) or not all(shapes[1]):
        return None, f"no geometry size: {shapes[0][0]}x{shapes[0][1]} vs {shapes[1][0]}x{shapes[1][1]}"
    try:
        depths = [np.fromfile(side["depth_artifact"], dtype="<f4").reshape(shape)
                  for side, shape in zip((candidate, native), shapes)]
        masks = [np.fromfile(side["valid_mask_artifact"], dtype=np.uint8).reshape(shape).astype(bool)
                 for side, shape in zip((candidate, native), shapes)]
        points = [np.fromfile(side["points_artifact"], dtype="<f4").reshape(*shape, 3)
                  for side, shape in zip((candidate, native), shapes)]
    except (KeyError, OSError, ValueError) as error:
        return None, f"geometry artifacts unreadable: {error}"
    cand_fx, ref_fx = _focal_fx(candidate), _focal_fx(native)
    if cand_fx is None or ref_fx is None:
        return None, "missing or non-positive normalized_intrinsics focal length"
    if shapes[0] != shapes[1]:
        return False, f"size differs: {shapes[0][0]}x{shapes[0][1]} vs {shapes[1][0]}x{shapes[1][1]}"
    union = np.logical_or(*masks).sum()
    iou = float(np.logical_and(*masks).sum() / union) if union else 1.0
    both = (
        np.logical_and(*masks)
        & np.isfinite(depths[0])
        & np.isfinite(depths[1])
        & (depths[1] > 0)
        & np.isfinite(points[0]).all(axis=-1)
        & np.isfinite(points[1]).all(axis=-1)
    )
    if not both.any():
        return False, f"no jointly finite valid pixels (mask IoU {iou:.4f})"
    rel_depth = float(np.median(np.abs(depths[0][both] - depths[1][both]) / depths[1][both]))
    ref_norm = np.linalg.norm(points[1][both], axis=-1)
    diff_norm = np.linalg.norm(points[0][both] - points[1][both], axis=-1)
    rel_points = float(np.median(diff_norm / np.maximum(ref_norm, 1e-6)))
    rel_focal = abs(cand_fx - ref_fx) / ref_fx
    ok = (
        iou >= float(gate.get("min_mask_iou", 0.99))
        and rel_depth <= float(gate.get("max_median_relative_depth", 0.01))
        and rel_points <= float(gate.get("max_median_relative_point_error", 0.02))
        and rel_focal <= float(gate.get("max_relative_focal_error", 0.02))
    )
    return ok, (
        f"mask IoU {iou:.4f}, median rel depth {rel_depth:.4f}, "
        f"median rel points {rel_points:.4f}, rel focal {rel_focal:.4f}"
    )
