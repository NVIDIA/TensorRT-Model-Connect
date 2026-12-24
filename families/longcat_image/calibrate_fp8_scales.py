# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the LongCat denoiser.

Runs the Diffusers ``LongCatImageEditPipeline`` in BF16 over real image edits and records
``max(abs(input))`` of every quantized projection over all denoising steps and both guidance
branches (the statistic of ModelOpt's max calibration). The result is stored as ``amax / 448``
under the model config key in ``fp8_activation_scales.json``. Users never run this.

Usage::

    python -m families.longcat_image.calibrate_fp8_scales --model-dir SNAPSHOT \\
        --edits edits.json --output families/longcat_image/fp8_activation_scales.json

``edits.json`` is a list of ``{"image": path, "prompt": text}``. Each image is center-cropped
to a square and resized to 1024 x 1024, the default bundle profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import FP8_E4M3_MAX, INPUT_COLUMN_OFFSETS, projection_names, scale_key


def square(image, size=1024):
    """Center-crop ``image`` to a square and resize it to ``size`` x ``size`` RGB."""
    from PIL import Image

    image = image.convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize(
        (size, size), Image.Resampling.BICUBIC
    )


def record_maxima(transformer, names, offsets=None):
    """Attach hooks that keep the running ``max(abs(input))`` of each named module.

    ``offsets`` maps a module name suffix to the first input column that is quantized.
    """
    import torch

    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())
    missing = [name for name in names if name not in modules]
    if missing:
        raise KeyError(f"transformer has no module {missing[:3]}")
    handles = []
    for name in names:
        start = next(
            (column for suffix, column in (offsets or {}).items() if name.endswith("." + suffix)), 0
        )

        def hook(_module, args, name=name, start=start):
            value = float(args[0].detach()[..., start:].abs().amax().float())
            if not torch.isfinite(torch.tensor(value)):
                raise FloatingPointError(f"non-finite input to {name}")
            maxima[name] = max(maxima[name], value)

        handles.append(modules[name].register_forward_pre_hook(hook))
    return maxima, handles


def calibrate(model_dir, edits, *, steps=50, guidance=4.5, seed=0):
    import torch
    from diffusers import LongCatImageEditPipeline
    from PIL import Image

    pipe = LongCatImageEditPipeline.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    config = pipe.transformer.config
    names = projection_names(config.num_layers, config.num_single_layers)
    maxima, handles = record_maxima(pipe.transformer, names, INPUT_COLUMN_OFFSETS)
    try:
        for index, edit in enumerate(edits):
            with Image.open(edit["image"]) as opened, torch.inference_mode():
                pipe(
                    image=square(opened),
                    prompt=edit["prompt"],
                    negative_prompt="",
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=torch.Generator("cpu").manual_seed(seed + index),
                )
    finally:
        for handle in handles:
            handle.remove()
    unseen = [name for name, value in maxima.items() if value <= 0]
    if unseen:
        raise RuntimeError(f"no calibration data reached {unseen[:3]}")
    return scale_key(dict(config)), {name: value / FP8_E4M3_MAX for name, value in maxima.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--edits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=4.5)
    args = parser.parse_args(argv)
    edits = json.loads(args.edits.read_text(encoding="utf-8"))
    key, scales = calibrate(args.model_dir, edits, steps=args.steps, guidance=args.guidance)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[key] = scales
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
