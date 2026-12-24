# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent qualification prompts for FastHunyuan 64x64 5-frame FP32 video."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

LATENT_SHAPE = (1, 16, 2, 8, 8)
HEIGHT = 64
WIDTH = 64
NUM_FRAMES = 5
MAX_SEQUENCE_LENGTH = 16

PROMPTS = (
    ("red-ball", 337, 2, 6.0, "A red ball bounces on a wooden floor."),
    ("ocean-waves", 338, 1, 5.0, "Ocean waves roll onto a sandy beach."),
    ("ball-and-cube", 339, 2, 6.0, "A red ball &amp; a blue cube."),
    ("yellow-boat", 340, 2, 6.0, "A yellow boat floats on a calm blue lake."),
)


def initial_latents(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(LATENT_SHAPE).astype("<f4")


def records(count: int) -> list[dict]:
    result = []
    for tag, seed, steps, guidance, prompt in PROMPTS[:count]:
        raw = initial_latents(seed)
        latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(raw.tobytes()).decode()}}
        result.append(
            {
                "id": f"fast-hunyuan-{tag}-seed{seed}",
                "request": {
                    "prompt": prompt,
                    "height": HEIGHT,
                    "width": WIDTH,
                    "num_frames": NUM_FRAMES,
                    "num_steps": steps,
                    "guidance_scale": guidance,
                    "seed": seed,
                    "initial_latents_path": latent,
                },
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
