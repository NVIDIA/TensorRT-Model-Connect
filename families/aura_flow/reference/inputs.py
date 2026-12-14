# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent qualification prompts for AuraFlow v0.3 768x768."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

PROMPTS = (
    ("fox-umbrella", 410, "A whimsical watercolor illustration of a red fox holding a yellow umbrella in a rainy pine forest."),
    ("mountain-lake", 411, "A serene alpine lake reflecting snow-capped peaks at sunrise, crisp photography."),
    ("ceramic-teapot", 412, "A hand-painted blue ceramic teapot beside two cups on a linen tablecloth, studio lighting."),
    ("vintage-tram", 413, "A yellow vintage tram climbing a cobblestone street in Lisbon during golden hour."),
    ("botanical-glass", 414, "Inside a sunlit Victorian glass greenhouse filled with ferns and tropical orchids."),
)
NEGATIVE_PROMPT = "blurry, text, watermark"
HEIGHT = 768
WIDTH = 768
NUM_STEPS = 30
GUIDANCE_SCALE = 3.5


def records(count: int) -> list[dict]:
    shape = (1, 4, HEIGHT // 8, WIDTH // 8)
    result = []
    for tag, seed, prompt in PROMPTS[:count]:
        noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
        latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode()}}
        result.append({
            "id": f"auraflow-{tag}-seed{seed}",
            "request": {
                "prompt": prompt,
                "negative_prompt": NEGATIVE_PROMPT,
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
