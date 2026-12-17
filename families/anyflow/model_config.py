# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint and geometry contracts for the bidirectional AnyFlow 1.3B model."""

import json
from dataclasses import dataclass
from pathlib import Path


TEXT_TOKENS = 512


@dataclass(frozen=True)
class VideoProfile:
    height: int
    width: int
    frames: int

    def __post_init__(self) -> None:
        if (
            type(self.height) is not int
            or type(self.width) is not int
            or not 16 <= self.height <= 480
            or not 16 <= self.width <= 832
            or self.height % 16
            or self.width % 16
        ):
            raise ValueError("AnyFlow height and width must be multiples of 16 within 480x832")
        if type(self.frames) is not int or not 1 <= self.frames <= 81 or self.frames % 4 != 1:
            raise ValueError("AnyFlow frame count must equal 4n+1 within 1 through 81")

    @property
    def latent_shape(self) -> tuple[int, int, int, int]:
        return (self.frames // 4 + 1, 16, self.height // 8, self.width // 8)

    @property
    def patch_grid(self) -> tuple[int, int, int]:
        return (self.frames // 4 + 1, self.height // 16, self.width // 16)


def read_json(path: Path) -> dict:
    def object_from_pairs(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path.name} has a duplicate field: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"{path.name} has a non-finite number: {value}")

    config = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=object_from_pairs,
        parse_constant=reject_constant,
    )
    if not isinstance(config, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return config


def require_fields(config: dict, expected: dict, *, label: str) -> None:
    """Reject structural or numeric substitutions before weights are loaded."""
    for key, required in expected.items():
        if key not in config:
            raise ValueError(f"{label} is missing {key}")
        value = config[key]
        if isinstance(required, list):
            if not isinstance(value, list) or len(value) != len(required):
                raise ValueError(f"{label}.{key} must equal {required!r}")
            require_fields(
                dict(enumerate(value)), dict(enumerate(required)), label=f"{label}.{key}"
            )
        elif type(value) is not type(required) or value != required:
            raise ValueError(f"{label}.{key} must equal {required!r}")
