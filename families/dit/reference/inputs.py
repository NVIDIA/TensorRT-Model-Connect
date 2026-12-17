# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent ImageNet class prompts for DiT-XL-2-256 qualification."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

CASES = (
    ("volcano", 42),
    ("macaw", 73),
    ("golden retriever", 33),
    ("jellyfish", 107),
    ("coral reef", 973),
    ("espresso", 967),
)
HEIGHT = 256
WIDTH = 256
LATENT_SHAPE = (1, 4, 32, 32)
NUM_STEPS = 25
GUIDANCE_SCALE = 4.0


def _box_muller_latents(seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    count = int(np.prod(LATENT_SHAPE))
    pairs = (count + 1) // 2
    raw = rng.randint(0, 1 << 32, size=pairs * 2, dtype=np.uint64).astype(np.float64)
    u = (raw[0::2] + 0.5) / 4294967296.0
    v = (raw[1::2] + 0.5) / 4294967296.0
    radius = np.sqrt(-2.0 * np.log(u))
    angle = 2.0 * np.pi * v
    out = np.empty(pairs * 2, dtype=np.float32)
    out[0::2] = (radius * np.cos(angle)).astype(np.float32)
    out[1::2] = (radius * np.sin(angle)).astype(np.float32)
    return out[:count].reshape(LATENT_SHAPE)


def records(count: int) -> list[dict]:
    result = []
    for label, seed in CASES[:count]:
        noise = _box_muller_latents(seed)
        latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode()}}
        tag = label.replace(" ", "-")
        result.append({
            "id": f"dit-{tag}-seed{seed}",
            "request": {
                "prompt": label,
                "height": HEIGHT,
                "width": WIDTH,
                "num_steps": NUM_STEPS,
                "guidance_scale": GUIDANCE_SCALE,
                "seed": seed,
                "initial_latents_path": latent,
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
