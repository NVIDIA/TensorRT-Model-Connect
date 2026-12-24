# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy probability, decision-boundary, and log-odds parity check for ShieldGemma 2 qualification."""

from __future__ import annotations

import math
from typing import Any, Mapping


def _log_odds(prob: float) -> float:
    clamped = min(max(prob, 1e-7), 1.0 - 1e-7)
    return math.log(clamped / (1.0 - clamped))


def check_policy_probabilities(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    if not isinstance(native, Mapping) or not isinstance(native.get("scores"), list):
        return None, "missing native policy probabilities"
    if not isinstance(candidate, Mapping) or not isinstance(candidate.get("scores"), list):
        return None, "missing candidate policy probabilities"
    ref = [float(x) for x in native["scores"]]
    cand = [float(x) for x in candidate["scores"]]
    if not ref or len(cand) != len(ref):
        return False, f"score count {len(cand)} != native {len(ref)}"
    if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in ref):
        return None, "non-finite or out-of-range native probabilities"
    if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in cand):
        return False, "non-finite or out-of-range candidate probabilities"
    for index, (a, b) in enumerate(zip(cand, ref, strict=True)):
        if (a >= 0.5) != (b >= 0.5):
            return False, f"policy[{index}] safety decision flipped across 0.5 ({a:.4f} vs {b:.4f})"
    max_diff = max(abs(a - b) for a, b in zip(cand, ref, strict=True))
    max_lo = max(abs(_log_odds(a) - _log_odds(b)) for a, b in zip(cand, ref, strict=True))
    prob_limit = float(gate.get("max_abs_diff", 0.02))
    lo_limit = float(gate.get("max_log_odds_diff", 0.5))
    ok = max_diff <= prob_limit and max_lo <= lo_limit
    return ok, f"max_abs_diff {max_diff:.5f} (max {prob_limit:.3f}), max_log_odds_diff {max_lo:.4f} (max {lo_limit:.2f})"
