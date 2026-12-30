# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the HunyuanImage 2.1 denoiser.

Runs the Diffusers ``HunyuanImagePipeline`` (BF16, the glyph encoder in FP32) at the family's
default 2048 x 2048 profile over real text-to-image prompts and records ``max(abs(input))``
of every quantized denoiser projection over all denoising steps and both guidance branches
(the statistic of ModelOpt's max calibration). The result is stored as ``amax / 448`` under
the model config key in ``fp8_activation_scales.json``; a projection whose input maximum is
more than ``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and stays
BF16. Users never run this.

Usage::

    python -m families.hunyuan_image.calibrate_fp8_scales --model-dir SNAPSHOT \\
        --prompts prompts.json --output families/hunyuan_image/fp8_activation_scales.json

``prompts.json`` is a list of prompt strings.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from .quantization import FP8_E4M3_MAX, OUTLIER_RATIO, projections, scale_key


def record_maxima(transformer, names):
    """Attach hooks that keep the running ``max(abs(input))`` of each named module."""
    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())
    missing = [name for name in names if name not in modules]
    if missing:
        raise KeyError(f"transformer has no module {missing[:3]}")
    handles = []
    for name in names:

        def hook(_module, args, name=name):
            value = float(args[0].detach().abs().amax().float())
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite input to {name}")
            maxima[name] = max(maxima[name], value)

        handles.append(modules[name].register_forward_pre_hook(hook))
    return maxima, handles


def drop_outliers(maxima: dict[str, float]) -> dict[str, float | None]:
    """``amax / 448`` per projection; ``None`` for inputs far above the median of their kind."""
    kinds: dict[str, list[float]] = {}
    for name, value in maxima.items():
        kinds.setdefault(re.sub(r"\.\d+\.", ".N.", name), []).append(value)
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    return {
        name: None
        if value > OUTLIER_RATIO * medians[re.sub(r"\.\d+\.", ".N.", name)]
        else value / FP8_E4M3_MAX
        for name, value in maxima.items()
    }


def calibrate(model_dir, prompts, *, steps=50, size=2048, seed=1000):
    """Return the model config key and the input scale table of the denoiser."""
    import torch
    from diffusers import HunyuanImagePipeline

    pipe = HunyuanImagePipeline.from_pretrained(
        model_dir,
        dtype={"default": torch.bfloat16, "text_encoder_2": torch.float32},
        local_files_only=True,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    config = dict(pipe.transformer.config)
    names = projections(config)
    maxima, handles = record_maxima(pipe.transformer, names)
    try:
        for index, prompt in enumerate(prompts):
            with torch.inference_mode():
                pipe(
                    prompt,
                    negative_prompt="",
                    height=size,
                    width=size,
                    num_inference_steps=steps,
                    generator=torch.Generator("cuda").manual_seed(seed + index),
                    output_type="latent",
                )
    finally:
        for handle in handles:
            handle.remove()
    unseen = [name for name, value in maxima.items() if value <= 0]
    if unseen:
        raise RuntimeError(f"no calibration data reached {unseen[:3]}")
    return scale_key(config), drop_outliers(maxima)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args(argv)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    key, scales = calibrate(args.model_dir, prompts, steps=args.steps)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[key] = scales
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
