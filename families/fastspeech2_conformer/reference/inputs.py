# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned in-dictionary qualification prompts for FastSpeech2 Conformer (CMUdict words, <=128 phonemes)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPTS = (
    ("hello", "Hello world, this is a simple test of speech synthesis."),
    ("weather", "The weather is clear and bright this morning."),
    ("train", "The express train arrives at platform seven in five minutes."),
    ("music", "She played a short melody on the acoustic piano."),
)


def records(count: int) -> list[dict]:
    items = [
        {"id": sample_id, "request": {"prompt": text}, "label": text} for sample_id, text in PROMPTS
    ]
    return items[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
