# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict JSON objects from GLM-4 MoE checkpoint metadata."""

import json
import math


def _reject_constant(token: str) -> None:
    raise ValueError(f"GLM-4 MoE checkpoint JSON contains non-standard constant {token!r}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"GLM-4 MoE checkpoint JSON float overflows finite range: {token!r}")
    return value


def decode_object(text: str) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"GLM-4 MoE checkpoint JSON has duplicate key {key!r}")
            fields[key] = value
        return fields

    value = json.loads(
        text,
        object_pairs_hook=unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )
    if not isinstance(value, dict):
        raise ValueError("GLM-4 MoE checkpoint metadata must be a JSON object")
    return value
