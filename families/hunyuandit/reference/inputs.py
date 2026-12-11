# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent qualification prompts for HunyuanDiT v1.1 Distilled 1024x1024."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from families.hunyuandit.tests.reference import noise

PROMPTS = (
    ("lighthouse", 73, "A watercolor painting of a red lighthouse on a rocky coast, with a pale sky and white waves."),
    ("tea-house", 74, "A traditional wooden tea house beside a misty bamboo forest in early morning light."),
    ("orange-cat", 75, "An orange tabby cat sleeping on a stack of vintage hardcover books next to a sunlit window."),
    ("paper-lanterns", 76, "Warm glowing red paper lanterns hanging above a quiet stone alley at dusk."),
    ("sailboat", 77, "A white sailboat gliding across calm turquoise water beneath scattered cumulus clouds."),
)
NEGATIVE_PROMPT = "blur, noise, low resolution"
HEIGHT = 1024
WIDTH = 1024
NUM_STEPS = 25
GUIDANCE_SCALE = 5.0


def records(count: int) -> list[dict]:
    result = []
    for tag, seed, prompt in PROMPTS[:count]:
        initial = noise(np.random.RandomState(seed))
        latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(initial.astype("<f4").tobytes()).decode()}}
        result.append({
            "id": f"hunyuandit-{tag}-seed{seed}",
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
