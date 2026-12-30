# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a Deplot checkpoint.

Users never run this: the scales are committed in ``fp8_activation_scales.json``. The tool
runs the original float32 checkpoint in Transformers over a directory of chart images
(the committed table: 160 charts of the ChartQA validation split), with the published
chart-to-table question and greedy generation of up to 128 tokens, so the decoder
projections see decode-time inputs. For every projection of the recipe in
``quantization.py`` it keeps ``max(abs(input))`` and stores ``amax / 448`` (the statistic of
ModelOpt ``FP8_DEFAULT_CFG`` max calibration). A scale above 20 times the median of the same
projection in the other layers is stored as ``null`` (the projection stays unquantized).

    python -m families.deplot.calibrate_fp8_scales --model-dir <checkpoint> --images <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from families.deplot import quantization

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def scale_table(amax: dict[str, float], names: list[str]) -> dict[str, float | None]:
    """Turn input amax values into the stored scales, ``null`` for 20x-median outliers."""
    missing = [name for name in names if not amax.get(name, 0.0) > 0]
    if missing:
        raise RuntimeError(
            f"{len(missing)} projections saw no calibration input (first: {missing[:3]})"
        )
    raw = {name: amax[name] / quantization.FP8_E4M3_MAX for name in names}
    kinds: dict[str, list[float]] = {}
    for name in names:
        kinds.setdefault(quantization.kind(name), []).append(raw[name])
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    return {
        name: None
        if raw[name] > quantization.OUTLIER_RATIO * medians[quantization.kind(name)]
        else float(f"{raw[name]:.6e}")
        for name in names
    }


def collect_amax(model, processor, images, names, max_new_tokens=128) -> dict[str, float]:
    """Largest absolute input of every projection in ``names`` over greedy generation."""
    import torch

    modules = dict(model.named_modules())
    amax: dict[str, float] = {}
    hooks = []
    for name in names:
        if not isinstance(modules.get(name), torch.nn.Linear):
            raise KeyError(f"the Transformers model has no linear module {name}")

        def record(module, inputs, name=name):
            value = inputs[0].detach().abs().amax().float().item()
            amax[name] = max(amax.get(name, 0.0), value)

        hooks.append(modules[name].register_forward_pre_hook(record))
    try:
        for image in images:
            values = processor(images=image, text=quantization_prompt(), return_tensors="pt").to(
                model.device
            )
            with torch.inference_mode():
                model.generate(
                    **values, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1
                )
    finally:
        for hook in hooks:
            hook.remove()
    return amax


def quantization_prompt() -> str:
    from families.deplot.model import DEFAULT_PROMPT

    return DEFAULT_PROMPT


def calibrate(model_dir: Path, image_dir: Path, output: Path, max_new_tokens: int = 128) -> str:
    """Calibrate one checkpoint and merge its table into ``output``; returns the table key."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Pix2StructForConditionalGeneration

    from families.deplot.model import load_weights, resolve_config

    config = resolve_config(json.loads((model_dir / "config.json").read_text()))
    key = quantization.scale_key(load_weights(model_dir, config), config)
    names = quantization.projections(config)
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no chart images in {image_dir}")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Pix2StructForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32)
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    images = (Image.open(path).convert("RGB") for path in paths)
    table = scale_table(collect_amax(model, processor, images, names, max_new_tokens), names)
    stored = json.loads(output.read_text()) if output.exists() else {}
    stored[key] = table
    output.write_text(json.dumps(stored, indent=1) + "\n")
    nulls = sorted(name for name, value in table.items() if value is None)
    print(f"{key}: {len(table)} scales from {len(paths)} charts, unquantized: {nulls}")
    return key


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME,
    )
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.images, args.output, args.max_new_tokens)


if __name__ == "__main__":
    main()
