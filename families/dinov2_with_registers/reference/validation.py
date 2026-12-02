# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DINOv2 with registers' per-image E2E feature tolerance."""

import numpy as np


def compare(candidate: dict | None, native: dict | None, gate: dict) -> tuple[bool | None, str]:
    tolerance = float(gate["feature_atol"])
    for field in ("last_hidden_state", "pooler_output"):
        shape_field = f"{field}_shape"
        if any(not side or field not in side or shape_field not in side for side in (candidate, native)):
            return None, f"missing {field} values or shape"
        if candidate[shape_field] != native[shape_field]:
            return False, f"{field} shape differs"
        observed = np.asarray(candidate[field], dtype=np.float64).reshape(candidate[shape_field])
        expected = np.asarray(native[field], dtype=np.float64).reshape(native[shape_field])
        error = float(np.max(np.abs(observed - expected)))
        if not np.isfinite(error) or error > tolerance:
            return False, f"{field} maximum absolute error {error:g} exceeds {tolerance:g}"
    return True, f"token and pooled features within {tolerance:g}"
