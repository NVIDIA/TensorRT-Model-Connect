# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Koch observation inputs with deterministic flow noise for pi0 action-chunk parity."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests/data/koch"
NOISE_SHAPE = (50, 32)
SEEDS = (0, 7, 19, 31, 47, 73)


def records(count: int) -> list[dict]:
    observation = json.loads((FIXTURE_DIR / "observation.json").read_text(encoding="utf-8"))
    images = []
    for name, meta in observation["cameras"].items():
        png_bytes = (FIXTURE_DIR / meta["file"]).read_bytes()
        images.append({
            "name": name,
            "image_path": {"$file": {"suffix": ".png", "b64": base64.b64encode(png_bytes).decode()}},
        })
    base_noise = np.fromfile(FIXTURE_DIR / "noise.f32", dtype="<f4").reshape(NOISE_SHAPE)
    result = []
    for idx, seed in enumerate(SEEDS[:count]):
        if idx == 0:
            noise = base_noise
        else:
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(NOISE_SHAPE).astype(np.float32)
        result.append({
            "id": f"koch/ep0000/f000-seed{seed}",
            "cluster": f"seed{seed}",
            "request": {
                "images": images,
                "state": [float(v) for v in observation["state"]],
                "prompt": str(observation["task"]),
                "noise": [float(v) for v in noise.reshape(-1)],
            },
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
