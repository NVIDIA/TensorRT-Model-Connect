# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parsed chart-table parity validator for DePlot qualification."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Mapping


def _numeric_rows(text: str) -> dict[str, Decimal]:
    rows: dict[str, Decimal] = {}
    for line in text.replace("<0x0A>", "\n").splitlines():
        columns = [column.strip() for column in line.split("|")]
        if len(columns) != 2 or not columns[0]:
            continue
        try:
            value = Decimal(columns[1])
        except InvalidOperation:
            continue
        rows[columns[0]] = value
    return rows


def check_deplot_table_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare parsed chart table rows between TRTMC and the official Pix2Struct reference."""
    ref_text = native.get("text")
    cand_text = candidate.get("text")
    if not isinstance(ref_text, str) or not ref_text.strip():
        return None, "native missing table text"
    if not isinstance(cand_text, str) or not cand_text.strip():
        return False, "candidate missing table text"
    ref_rows = _numeric_rows(ref_text)
    cand_rows = _numeric_rows(cand_text)
    if not ref_rows:
        return None, "native produced no parseable numeric table rows"
    if cand_rows.keys() != ref_rows.keys():
        return False, f"row labels differ: candidate={sorted(cand_rows)} native={sorted(ref_rows)}"
    max_rel = Decimal(str(gate.get("max_relative_error", "0.02")))
    for label, expected in ref_rows.items():
        actual = cand_rows[label]
        denom = abs(expected) if expected != 0 else Decimal("1")
        if abs(actual - expected) / denom > max_rel:
            return False, f"row {label!r} mismatch: candidate={actual} native={expected}"
    return True, f"matched {len(ref_rows)} numeric table rows"
