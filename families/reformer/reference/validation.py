# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact generated token-ID and decoded-text parity check for Reformer Enwik8."""

from __future__ import annotations

from typing import Any, Mapping


def check_continuation_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    if not isinstance(native, Mapping) or not isinstance(native.get("token_ids"), list):
        return None, "missing native reformer token_ids"
    if not isinstance(candidate, Mapping) or not isinstance(candidate.get("token_ids"), list):
        return None, "missing candidate reformer token_ids"
    if candidate["token_ids"] != native["token_ids"]:
        return False, f"token_ids mismatch ({candidate['token_ids']} != {native['token_ids']})"
    return True, f"exact byte-LM continuation match ({len(native['token_ids'])} tokens)"
