# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint patch-token (last_hidden_state) and summary (pooler_output) parity check for C-RADIO."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


def _vector_parity(actual: Any, expected: Any, min_cos: float, max_rel_l2: float, name: str) -> tuple[bool | None, str]:
    if expected is None:
        return None, f"missing native {name}"
    if actual is None:
        return False, f"missing candidate {name}"
    a = np.asarray(actual, dtype=np.float64).ravel()
    b = np.asarray(expected, dtype=np.float64).ravel()
    if b.size == 0 or not np.isfinite(b).all():
        return None, f"invalid native {name}"
    if a.shape != b.shape or not np.isfinite(a).all():
        return False, f"candidate {name} shape/finiteness mismatch ({a.shape} vs {b.shape})"
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if norm_b == 0.0:
        return (norm_a == 0.0), f"{name} zero-norm check"
    if norm_a == 0.0:
        return False, f"candidate {name} has zero norm"
    cos = float(np.dot(a, b) / (norm_a * norm_b))
    rel_l2 = float(np.linalg.norm(a - b) / norm_b)
    ok = math.isfinite(cos) and math.isfinite(rel_l2) and cos >= min_cos and rel_l2 <= max_rel_l2
    return ok, f"{name}: cos={cos:.6f}, rel_l2={rel_l2:.5f}"


def check_radio_features(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    if not isinstance(native, Mapping):
        return None, "missing native C-RADIO observation"
    if not isinstance(candidate, Mapping):
        return None, "missing candidate C-RADIO observation"
    min_cos = float(gate.get("min_cosine", 0.999))
    max_rel = float(gate.get("max_relative_l2", 0.02))
    ok_p, msg_p = _vector_parity(candidate.get("last_hidden_state"), native.get("last_hidden_state"), min_cos, max_rel, "patches")
    ok_s, msg_s = _vector_parity(candidate.get("pooler_output"), native.get("pooler_output"), min_cos, max_rel, "summary")
    if ok_p is None or ok_s is None:
        return None, f"{msg_p}; {msg_s}"
    return bool(ok_p and ok_s), f"{msg_p}; {msg_s}"
