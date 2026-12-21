# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered and reversed views of the family's licensed eight-frame regression clip."""

import argparse
import base64
import json
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "tests/data"
    paths = [data / f"poi-{index:02}.png" for index in range(1, 9)]
    frames = [{"$file": {"suffix": ".png", "b64": base64.b64encode(path.read_bytes()).decode()}} for path in paths]
    clips = [("ordered", frames), ("reversed", frames[::-1])]
    print(json.dumps([{"id": name, "request": {"frame_paths": clip}} for name, clip in clips[:args.count]]))
