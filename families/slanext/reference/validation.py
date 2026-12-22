# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact HTML table-structure and token-ID parity check for SLANeXt qualification."""

from __future__ import annotations

from typing import Any, Mapping


def check_table_structure_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    if not isinstance(native, Mapping) or not isinstance(native.get("text"), str):
        return None, "missing native table structure output"
    if not isinstance(candidate, Mapping) or not isinstance(candidate.get("text"), str):
        return None, "missing candidate table structure output"
    if candidate["text"] != native["text"]:
        return False, f"HTML table structure mismatch (len {len(candidate['text'])} vs native {len(native['text'])})"
    ref_ids = native.get("token_ids")
    cand_ids = candidate.get("token_ids")
    if isinstance(ref_ids, list) and isinstance(cand_ids, list) and cand_ids != ref_ids:
        return False, f"table structure token_ids mismatch (len {len(cand_ids)} vs native {len(ref_ids)})"
    return True, f"exact HTML table structure match ({len(native['text'])} chars)"
