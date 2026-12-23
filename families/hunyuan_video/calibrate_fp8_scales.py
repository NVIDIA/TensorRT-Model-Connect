# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the FP8 input scales of the Hunyuan Video transformer.

Runs the original Diffusers pipeline in fp32 over fixed calibration prompts, seeds, step
counts and guidance values at the family's 5-frame 64x64 profile, records ``max(abs(input))``
of every recipe projection over all denoising steps, and writes ``amax / 448`` per projection
into ``fp8_activation_scales.json`` under the model config key. A projection whose scale is
above ``OUTLIER_RATIO`` times the median of its kind is written as ``null`` (stays bf16).
Users never run this; only a new model config needs it.

    python -m families.hunyuan_video.calibrate_fp8_scales CHECKPOINT_DIR
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from families.hunyuan_video.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

SUBJECTS = (
    "A horse",
    "A child",
    "A robot",
    "A bird",
    "A car",
    "A train",
    "A fox",
    "An old man",
    "A dancer",
    "A fish",
    "A butterfly",
    "A chef",
)
ACTIONS = (
    "runs through a field",
    "jumps over a fence",
    "walks in the rain",
    "spins slowly",
    "moves along a river",
    "turns toward the camera",
    "rests under a tree",
    "crosses a bridge",
)
SCENES = (
    "A waterfall in a green jungle.",
    "Fireworks over a harbor at night.",
    "A desert road under a blue sky.",
    "Leaves blow across a park path.",
    "A tiger looks at the camera.",
    "Smoke rises from a chimney.",
    "A spaceship lands on the moon.",
    "Two people dance in a ballroom.",
    "A bowl of fruit on a table.",
    "Lightning strikes over the sea.",
    "A small boat in a storm.",
    "Children play in a fountain.",
)


def calibration_requests():
    """Return the fixed ``(prompt, steps, guidance, seed)`` calibration requests."""
    import numpy as np

    prompts = [f"{s} {ACTIONS[i % 4]}." for i, s in enumerate(SUBJECTS)]
    prompts += [f"{s} {ACTIONS[(i + 1) % 4]}." for i, s in enumerate(SUBJECTS)]
    prompts += list(SCENES)
    rng = np.random.default_rng(7)
    steps = rng.choice([1, 2, 3, 4, 6, 8], len(prompts))
    guidance = rng.choice([1.0, 3.0, 5.0, 6.0, 8.0, 12.0], len(prompts))
    return [
        (p, int(s), float(g), 9000 + i)
        for i, (p, s, g) in enumerate(zip(prompts, steps, guidance, strict=True))
    ]


def kind(name: str) -> str:
    """Projection kind: the name with its block index replaced."""
    return re.sub(r"\.\d+\.", ".N.", name)


def scales_from_amax(amax: dict[str, float], names: list[str]) -> dict[str, float | None]:
    """``amax / 448`` per projection; outliers of their kind become ``None``."""
    missing = [n for n in names if not amax.get(n, 0) > 0]
    if missing:
        raise RuntimeError(
            f"calibration saw no input for {len(missing)} projections: {missing[:3]}"
        )
    medians = {}
    for name in names:
        medians.setdefault(kind(name), []).append(amax[name])
    medians = {k: statistics.median(v) for k, v in medians.items()}
    return {
        n: None if amax[n] > OUTLIER_RATIO * medians[kind(n)] else amax[n] / FP8_E4M3_MAX
        for n in names
    }


def calibrate(root: Path) -> tuple[str, dict[str, float | None]]:
    import numpy as np
    import torch
    from diffusers import HunyuanVideoPipeline
    from torch.nn.attention import SDPBackend, sdpa_kernel

    pipe = HunyuanVideoPipeline.from_pretrained(root, torch_dtype=torch.float32).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    cfg = dict(pipe.transformer.config)
    names = projections(cfg)
    modules = dict(pipe.transformer.named_modules())
    amax = {}

    def hook(name):
        def record(_module, args):
            value = args[0].detach().float().abs().amax()
            amax[name] = torch.maximum(amax[name], value) if name in amax else value

        return record

    handles = [modules[n].register_forward_pre_hook(hook(n)) for n in names]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for prompt, steps, guidance, seed in calibration_requests():
            latents = np.random.default_rng(seed).standard_normal((1, 16, 2, 8, 8))
            pipe(
                prompt=prompt,
                height=64,
                width=64,
                num_frames=5,
                num_inference_steps=steps,
                guidance_scale=guidance,
                max_sequence_length=16,
                output_type="latent",
                latents=torch.from_numpy(latents.astype(np.float32)).cuda(),
            )
    for h in handles:
        h.remove()
    return scale_key(cfg), scales_from_amax({k: float(v) for k, v in amax.items()}, names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    key, scales = calibrate(args.checkpoint)
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[key] = scales
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(key, sum(v is None for v in scales.values()), "outliers of", len(scales))


if __name__ == "__main__":
    main()
