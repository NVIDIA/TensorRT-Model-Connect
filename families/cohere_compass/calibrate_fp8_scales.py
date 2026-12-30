# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a Cohere Compass checkpoint.

Users never run this: the scales are committed in ``fp8_activation_scales.json``. The tool
runs the original BF16 checkpoint in Transformers over a directory of images (the committed
table: 64 charts of the ChartQA validation split), each with one of ``PROMPTS`` in turn and
greedy generation of up to 48 tokens, so the projections see prefill and decode inputs. For
every projection of the recipe in ``quantization.py`` it keeps ``max(abs(input))`` and stores
``amax / 448`` (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration). A scale above
20 times the median of the same projection in the other layers is stored as ``null`` (the
projection stays unquantized).

    python -m families.cohere_compass.calibrate_fp8_scales --model-dir <checkpoint> --images <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from families.cohere_compass import quantization

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
PROMPTS = (
    "Describe this chart.",
    "What is the title of this chart? Answer briefly.",
    "Read all the text in this image.",
)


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


def collect_amax(model, processor, samples, names, max_new_tokens=48) -> dict[str, float]:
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
        for image, prompt in samples:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            values = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                model.generate(**values, max_new_tokens=max_new_tokens, do_sample=False)
    finally:
        for hook in hooks:
            hook.remove()
    return amax


def calibrate(model_dir: Path, image_dir: Path, output: Path, max_new_tokens: int = 48) -> str:
    """Calibrate one checkpoint and merge its table into ``output``; returns the table key."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from families.cohere_compass.checkpoint import Checkpoint, read_object
    from families.cohere_compass.config import parse_config

    cfg = parse_config(read_object(model_dir / "config.json"))
    key = quantization.scale_key(Checkpoint(model_dir, cfg), cfg)
    names = quantization.projections(cfg)
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no images in {image_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="eager"
    )
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    samples = (
        (Image.open(path).convert("RGB"), PROMPTS[index % len(PROMPTS)])
        for index, path in enumerate(paths)
    )
    table = scale_table(collect_amax(model, processor, samples, names, max_new_tokens), names)
    stored = json.loads(output.read_text()) if output.exists() else {}
    stored[key] = table
    output.write_text(json.dumps(stored, indent=1) + "\n")
    nulls = sorted(name for name, value in table.items() if value is None)
    print(f"{key}: {len(table)} scales from {len(paths)} images, unquantized: {nulls}")
    return key


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME,
    )
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.images, args.output, args.max_new_tokens)


if __name__ == "__main__":
    main()
