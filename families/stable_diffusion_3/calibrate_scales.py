# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer script: calibrate the static FP8 activation scales of the SD3 MMDiT.

Runs the official diffusers ``StableDiffusion3Pipeline`` in BF16 over real prompts at the
given image sizes and records the absolute maximum of the input of every quantizable MMDiT
projection over all denoising steps (classifier-free guidance on, both branches). The scale
is ``amax / 448`` (max calibration, the statistic of ModelOpt ``FP8_DEFAULT_CFG``). A projection whose amax is above 20x the median of its
kind is written as ``null`` and stays BF16. Users never run this script: ``--quantization
fp8`` reads the packaged JSON.

    python -m families.stable_diffusion_3.calibrate_scales /path/to/stable-diffusion-3.5-medium \
        prompts.txt --sizes 1024,512 -o families/stable_diffusion_3/data/sd3.5-medium-scales.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import FP8_E4M3_MAX, OUTLIER_FACTOR, model_key, projection_kind, projection_names

NEGATIVE_PROMPT = "blurry, low quality"


def scales_from_amax(amax: dict[str, float]) -> dict[str, float | None]:
    """FP8 activation scales; ``None`` for a projection above ``OUTLIER_FACTOR`` x the median of its kind."""
    import numpy as np

    kinds: dict[str, list[float]] = {}
    for name, value in amax.items():
        kinds.setdefault(projection_kind(name), []).append(value)
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    result: dict[str, float | None] = {}
    for name, value in amax.items():
        if not value > 0 or value > OUTLIER_FACTOR * medians[projection_kind(name)]:
            result[name] = None
        else:
            result[name] = float(value) / FP8_E4M3_MAX
    return result


def calibrate(
    model_dir: Path,
    cfg: dict,
    prompts: list[str],
    sizes: list[int],
    steps: int,
    guidance: float,
    length: int,
) -> dict[str, float]:
    import torch
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(
        "cuda"
    )
    pipe.set_progress_bar_config(disable=True)
    names = projection_names(cfg)
    amax = dict.fromkeys(names, 0.0)
    modules = dict(pipe.transformer.named_modules())

    def hook(name: str):
        def record(_module, args):
            amax[name] = max(amax[name], float(args[0].detach().abs().amax().float()))

        return record

    for name in names:
        modules[name].register_forward_pre_hook(hook(name))
    for size in sizes:
        for index, prompt in enumerate(prompts):
            with torch.no_grad():
                pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    height=size,
                    width=size,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    max_sequence_length=length,
                    generator=torch.Generator("cpu").manual_seed(100 + index),
                    output_type="latent",
                )
    missing = [name for name, value in amax.items() if not value > 0]
    if missing:
        raise RuntimeError(f"no calibration data reached {missing[:4]}")
    return amax


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prompts", type=Path, help="text file, one prompt per line")
    parser.add_argument("--sizes", default="1024,512")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance", type=float, default=4.5)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--amax-output", type=Path, help="also write the raw amax values here")
    args = parser.parse_args(argv)
    from .config import resolve
    from .quantization import weight_sums
    from .weights import load_component

    sizes = [int(size) for size in args.sizes.split(",")]
    cfg = resolve(
        args.model_dir,
        height=sizes[0],
        width=sizes[0],
        max_sequence_length=args.max_sequence_length,
    )["transformer"]
    prompts = [
        line.strip()
        for line in args.prompts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    amax = calibrate(
        args.model_dir, cfg, prompts, sizes, args.steps, args.guidance, args.max_sequence_length
    )
    if args.amax_output:
        args.amax_output.write_text(json.dumps(amax, indent=1) + "\n", encoding="utf-8")
    payload = {
        "model": model_key(cfg),
        "weight_abs_sums": weight_sums(load_component(args.model_dir, "transformer")),
        "calibration": f"{len(prompts)} prompts x sizes {sizes}, {args.steps} steps, guidance {args.guidance}, "
        "max of |input| / 448",
        "scales": scales_from_amax(amax),
    }
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
