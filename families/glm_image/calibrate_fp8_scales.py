# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the GLM-Image DiT denoiser.

Runs the Diffusers ``GlmImagePipeline`` in BF16 over real text-to-image prompts and records
``max(abs(input))`` of every quantized denoiser projection over all denoising steps and both
guidance branches (the statistic of ModelOpt's max calibration). The result is stored as
``amax / 448`` under the model config key in ``fp8_activation_scales.json``. Users never run
this.

Usage::

    python -m families.glm_image.calibrate_fp8_scales --model-dir SNAPSHOT \\
        --prompts prompts.json --output families/glm_image/fp8_activation_scales.json

``prompts.json`` is a list of prompt strings. Images are generated at 1024 x 1024, the
default bundle profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import FP8_E4M3_MAX, projection_names, scale_key


def record_maxima(transformer, names):
    """Attach hooks that keep the running ``max(abs(input))`` of each named module."""
    import torch

    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())
    missing = [name for name in names if name not in modules]
    if missing:
        raise KeyError(f"transformer has no module {missing[:3]}")
    handles = []
    for name in names:

        def hook(_module, args, name=name):
            value = float(args[0].detach().abs().amax().float())
            if not torch.isfinite(torch.tensor(value)):
                raise FloatingPointError(f"non-finite input to {name}")
            maxima[name] = max(maxima[name], value)

        handles.append(modules[name].register_forward_pre_hook(hook))
    return maxima, handles


def calibrate(model_dir, prompts, *, names=None, steps=50, guidance=1.5, size=1024, seed=0):
    """Return the model config key and ``{projection: amax / 448}`` of the denoiser."""
    import torch
    from diffusers import GlmImagePipeline

    pipe = GlmImagePipeline.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    config = pipe.transformer.config
    names = names or projection_names(config.num_layers)
    maxima, handles = record_maxima(pipe.transformer, names)
    try:
        for index, prompt in enumerate(prompts):
            with torch.inference_mode():
                pipe(
                    prompt=prompt,
                    height=size,
                    width=size,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=torch.Generator("cuda").manual_seed(seed + index),
                )
    finally:
        for handle in handles:
            handle.remove()
    unseen = [name for name, value in maxima.items() if value <= 0]
    if unseen:
        raise RuntimeError(f"no calibration data reached {unseen[:3]}")
    key = scale_key(config.num_layers, config.num_attention_heads * config.attention_head_dim)
    return key, {name: value / FP8_E4M3_MAX for name, value in maxima.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=1.5)
    args = parser.parse_args(argv)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    key, scales = calibrate(args.model_dir, prompts, steps=args.steps, guidance=args.guidance)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[key] = scales
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
