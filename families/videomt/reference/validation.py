# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic segmentation mask agreement check (geometry, integer labels, pixel accuracy, and mIoU)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _extract_mask(obs: Mapping[str, Any] | None, side: str) -> tuple[np.ndarray | None, str | None]:
    if not isinstance(obs, Mapping) or not isinstance(obs.get("mask"), list):
        return None, f"missing {side} segmentation mask"
    h, w = obs.get("height"), obs.get("width")
    if type(h) is not int or type(w) is not int or h <= 0 or w <= 0:
        return None, f"invalid {side} mask dimensions ({h}x{w})"
    raw = obs["mask"]
    if len(raw) != h * w:
        return None, f"{side} mask length {len(raw)} != {h}*{w}"
    if not all(type(v) is int for v in raw):
        return None, f"{side} mask contains non-integer labels"
    return np.asarray(raw, dtype=np.int32).reshape(h, w), None


def check_mask_agreement(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    ref, ref_err = _extract_mask(native, "native")
    if ref is None:
        return None, str(ref_err)
    cand, cand_err = _extract_mask(candidate, "candidate")
    if cand is None:
        if cand_err and ("dimensions" in cand_err or "length" in cand_err or "non-integer" in cand_err):
            return False, cand_err
        return None, str(cand_err)
    if cand.shape != ref.shape:
        return False, f"mask geometry {cand.shape} != native {ref.shape}"
    pixel_acc = float(np.mean(cand == ref))
    labels = np.union1d(cand, ref)
    ious = [
        float(np.logical_and(cand == lbl, ref == lbl).sum())
        / float(np.logical_or(cand == lbl, ref == lbl).sum())
        for lbl in labels
    ]
    miou = float(np.mean(ious)) if ious else 1.0
    min_acc = float(gate.get("min_pixel_accuracy", 0.99))
    min_miou = float(gate.get("min_miou", 0.95))
    ok = pixel_acc >= min_acc and miou >= min_miou
    return ok, f"pixel_acc={pixel_acc:.4f} (min {min_acc}), mIoU={miou:.4f} (min {min_miou})"
