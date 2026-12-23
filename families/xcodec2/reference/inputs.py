# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic speech-codec token files (.i32) for XCodec2 ``decode_audio_codes`` parity."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

FRAMES = 246
CODEBOOK_SIZE = 65536
SEEDS = (11, 23, 37, 53, 71, 89)


def records(count: int) -> list[dict]:
    result = []
    for seed in SEEDS[:count]:
        rng = np.random.default_rng(seed)
        codes = rng.integers(0, CODEBOOK_SIZE, size=(1, 1, FRAMES), dtype=np.int32)
        payload = {
            "$file": {
                "suffix": ".i32",
                "b64": base64.b64encode(codes.astype("<i4").tobytes()).decode(),
            }
        }
        result.append(
            {
                "id": f"xcodec2-seed{seed}",
                "request": {"codes_path": payload, "frames": FRAMES, "codebooks": 1},
            }
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
