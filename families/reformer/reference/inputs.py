# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Byte-encoded English prompts for Reformer Enwik8 greedy continuation parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPTS = (
    ("reformer-wiki-0", "The history of computing begins with "),
    ("reformer-wiki-1", "In mathematics, a prime number is "),
    ("reformer-wiki-2", "Water boils at one hundred degrees "),
    ("reformer-wiki-3", "The Pacific Ocean is the largest "),
    ("reformer-wiki-4", "Albert Einstein published the theory of "),
    ("reformer-wiki-5", "Photosynthesis converts sunlight into "),
)


def _encode_bytes(text: str) -> list[int]:
    return [byte + 2 for byte in text.encode("utf-8")]


def records(count: int) -> list[dict]:
    return [
        {"id": sample_id, "request": {"token_ids": _encode_bytes(prompt), "max_new_tokens": 16}}
        for sample_id, prompt in PROMPTS[:count]
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
