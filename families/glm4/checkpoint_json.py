# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict JSON objects from GLM4 checkpoint metadata."""

import json


def decode_object(text: str) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"GLM4 checkpoint JSON has duplicate key {key!r}")
            fields[key] = value
        return fields

    value = json.loads(text, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError("GLM4 checkpoint metadata must be a JSON object")
    return value
