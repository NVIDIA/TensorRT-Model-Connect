# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversion-parity check for OneFormer semantic segmentation label maps."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def check_semantic_mask_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare per-pixel semantic class labels against the native OneFormer map."""
    if not candidate or not native or "mask" not in candidate or "mask" not in native:
        return None, "missing segmentation mask"
    mine = np.asarray(candidate["mask"], dtype=np.int64)
    theirs = np.asarray(native["mask"], dtype=np.int64)
    if not mine.size or not theirs.size:
        return None, "empty segmentation mask"
    if (
        mine.shape != theirs.shape
        or candidate.get("height") != native.get("height")
        or candidate.get("width") != native.get("width")
    ):
        return False, (
            f"shape {candidate.get('height')}x{candidate.get('width')} ({mine.size}) "
            f"vs {native.get('height')}x{native.get('width')} ({theirs.size})"
        )
    agreement = float(np.mean(mine == theirs))
    floor = float(gate.get("min_pixel_accuracy", 0.99))
    return agreement >= floor, f"pixel agreement {agreement:.5f} (min {floor:.5f})"
