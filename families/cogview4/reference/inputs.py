# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent qualification prompts for CogView4-6B 512x512."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

PROMPTS = (
    ("open-sign", 42, "A wooden sign reading 'OPEN' beside a cherry red sports car on a sunny coastal road, photorealistic"),
    ("coffee-cup", 43, "A white ceramic coffee cup with latte art on a rustic oak table in soft morning sunlight, photorealistic"),
    ("neon-rain", 44, "A quiet wet city street at night reflecting colorful storefront neon lights, cinematic photo"),
    ("autumn-bridge", 45, "A stone arch bridge over a clear stream surrounded by orange and golden autumn trees"),
    ("brass-compass", 46, "An antique brass compass resting on an old parchment nautical map, sharp studio macro"),
)
HEIGHT = 512
WIDTH = 512
LATENT_CHANNELS = 16
NUM_STEPS = 25
CFG_SCALE = 3.5


def records(count: int) -> list[dict]:
    shape = (1, LATENT_CHANNELS, HEIGHT // 8, WIDTH // 8)
    result = []
    for tag, seed, prompt in PROMPTS[:count]:
        noise = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
        latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode()}}
        result.append({
            "id": f"cogview4-{tag}-seed{seed}",
            "request": {
                "prompt": prompt,
                "negative_prompt": "",
                "height": HEIGHT,
                "width": WIDTH,
                "num_steps": NUM_STEPS,
                "cfg_scale": CFG_SCALE,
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
