# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic token-ID sequences for Doge original-checkpoint token-feature parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

VOCAB_SIZE = 32768
LENGTHS = (1, 2, 4, 5, 8, 12, 13, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64)


def records(count: int) -> list[dict]:
    result = []
    for idx, length in enumerate(LENGTHS[:count]):
        stride = 71 + idx * 13
        ids = [int((pos * stride + 2 + idx) % VOCAB_SIZE) for pos in range(length)]
        if length > 1:
            ids[1] = VOCAB_SIZE - 1
        if length > 2:
            ids[2] = 2
        result.append({"id": f"doge-len{length}-{idx}", "request": {"token_ids": ids}})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
