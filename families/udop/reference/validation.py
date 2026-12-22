# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact generated text and token-ID parity check for UDOP qualification."""

from __future__ import annotations

from typing import Any, Mapping


def check_udop_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    if not isinstance(native, Mapping) or not isinstance(native.get("text"), str):
        return None, "missing native UDOP output"
    if not isinstance(candidate, Mapping) or not isinstance(candidate.get("text"), str):
        return None, "missing candidate UDOP output"
    if candidate["text"] != native["text"]:
        return False, f"UDOP text mismatch ({candidate['text']!r} != {native['text']!r})"
    ref_ids = native.get("token_ids")
    cand_ids = candidate.get("token_ids")
    if isinstance(ref_ids, list) and isinstance(cand_ids, list) and cand_ids != ref_ids:
        return False, f"UDOP token_ids mismatch ({cand_ids} != {ref_ids})"
    return True, f"exact UDOP match ({native['text']!r})"
