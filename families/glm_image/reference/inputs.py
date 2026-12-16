# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent qualification prompts for GLM-Image 1024x1024 (greedy AR prior)."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

PROMPTS = (
    ("hello-sign", 42, "A wooden sign reading 'HELLO' standing in a sunlit green meadow, photorealistic"),
    ("cafe-menu", 43, "A chalkboard menu reading 'CAFE' outside a cozy brick bakery in warm daylight, photorealistic"),
    ("glass-vase", 44, "A clear glass vase with yellow tulips on a marble windowsill overlooking a calm sea"),
    ("mountain-cabin", 45, "A snow-covered log cabin with glowing warm windows under a deep blue twilight sky"),
    ("red-bicycle", 46, "A classic red bicycle leaning against a sunlit pastel stucco wall with potted lavender"),
)
HEIGHT = 1024
WIDTH = 1024
LATENT_CHANNELS = 16
NUM_STEPS = 30
CFG_SCALE = 1.5


def records(count: int) -> list[dict]:
    shape = (1, LATENT_CHANNELS, HEIGHT // 8, WIDTH // 8)
    result = []
    for tag, seed, prompt in PROMPTS[:count]:
        noise = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
        latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode()}}
        result.append({
            "id": f"glm-image-{tag}-seed{seed}",
            "request": {
                "prompt": prompt,
                "height": HEIGHT,
                "width": WIDTH,
                "num_steps": NUM_STEPS,
                "cfg_scale": CFG_SCALE,
                "ar_do_sample": False,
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
