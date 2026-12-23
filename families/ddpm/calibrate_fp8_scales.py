# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer step: calibrate the static FP8 activation scales of the DDPM UNet convolutions.

Runs the Diffusers FP32 UNet and DDPM scheduler over ``--seeds`` noise seeds with
``--steps`` sampling steps (the steps cover the whole timestep range), records the largest
absolute input of every quantized convolution (see ``quantization.quantized_names``) and writes
``max / 448`` into ``fp8_activation_scales.json`` under the key of the UNet model config.
Users never run this; builds read the committed file.

    python -m families.ddpm.calibrate_fp8_scales --model-dir <checkpoint> [--seeds 64 --steps 100]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from families.ddpm import quantization
from families.ddpm.reference.noise import gaussian_draws

# Calibration seeds start here; tests and measurements use other seeds.
SEED_OFFSET = 10_000


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / quantization.ACTIVATION_SCALES_FILENAME,
    )
    return parser.parse_args(argv)


def calibrate(model, scheduler_factory, names, seeds, steps, device="cuda"):
    """``max(abs(input)) / 448`` of each convolution in ``names`` over the sampling runs."""
    import torch

    amax = dict.fromkeys(names, 0.0)
    modules = dict(model.named_modules())
    hooks = []
    for name in names:

        def record(module, inputs, name=name):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        hooks.append(modules[name].register_forward_pre_hook(record))
    try:
        for seed in range(SEED_OFFSET, SEED_OFFSET + seeds):
            scheduler = scheduler_factory()
            scheduler.set_timesteps(steps)
            size = model.config.sample_size
            noise = np.random.default_rng(seed).standard_normal(
                (1, 3, size, size), dtype=np.float32
            )
            image = torch.from_numpy(noise).to(device)
            with (
                patch("diffusers.schedulers.scheduling_ddpm.randn_tensor", gaussian_draws(seed)),
                torch.inference_mode(),
            ):
                for timestep in scheduler.timesteps:
                    image = scheduler.step(
                        model(image, timestep).sample, timestep, image
                    ).prev_sample
    finally:
        for hook in hooks:
            hook.remove()
    return {name: value / quantization.FP8_E4M3_MAX for name, value in sorted(amax.items())}


def main(argv=None):
    import torch
    from diffusers import DDPMScheduler, UNet2DModel
    from safetensors.numpy import load_file

    args = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((args.model_dir / "config.json").read_text())
    weights = load_file(str(args.model_dir / "diffusion_pytorch_model.safetensors"))
    model = UNet2DModel.from_pretrained(args.model_dir, use_safetensors=True).cuda().eval()
    scales = calibrate(
        model,
        lambda: DDPMScheduler.from_pretrained(args.model_dir),
        quantization.quantized_names(weights),
        args.seeds,
        args.steps,
    )
    table = json.loads(args.output.read_text()) if args.output.is_file() else {}
    table[quantization.scale_key(config)] = scales
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(scales)} scales for {quantization.scale_key(config)} to {args.output}")


if __name__ == "__main__":
    main()
