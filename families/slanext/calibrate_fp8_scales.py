# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 input scales of the SLANeXt encoder MLP.

Runs the Transformers FP32 model over a folder of wired table images and records, for every
projection listed in ``quantization.projections``, ``max(abs(input)) / 448`` over all images
(max calibration, the statistic of ModelOpt ``FP8_DEFAULT_CFG``). The table is written in
the layout of ``fp8_activation_scales.json``. Users never run this; builds read the file.

    python -m families.slanext.calibrate_fp8_scales --checkpoint <dir> --images <dir> \\
        --output families/slanext/fp8_activation_scales.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import VISION
from .quantization import FP8_E4M3_MAX, projections, scale_key

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def module_names() -> dict[str, str]:
    """Map Transformers module names to the checkpoint projection names they compute."""
    return {name: name for name in projections(VISION)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="SLANeXt checkpoint dir")
    parser.add_argument("--images", type=Path, required=True, help="folder of table images")
    parser.add_argument("--output", type=Path, required=True, help="scale table to update")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def calibrate(checkpoint: Path, images: list[Path], device: str) -> dict[str, float]:
    import torch
    from PIL import Image
    from transformers import SLANeXtForTableRecognition, SLANeXtImageProcessor

    processor = SLANeXtImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = SLANeXtForTableRecognition.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32
    )
    model = model.eval().to(device)
    targets, amax = module_names(), {}
    for name, module in model.named_modules():
        if name in targets:

            def record(_module, args, key=targets[name]):
                value = float(args[0].detach().abs().max())
                amax[key] = max(amax.get(key, 0.0), value)

            module.register_forward_pre_hook(record)
    with torch.inference_mode():
        for path in images:
            with Image.open(path) as image:
                inputs = processor(images=image.convert("RGB"), return_tensors="pt")
            model(**{key: value.to(device) for key, value in inputs.items()})
    missing = sorted(set(targets.values()) - set(amax))
    if missing or any(value <= 0 for value in amax.values()):
        raise RuntimeError(f"calibration did not reach every projection: {missing[:3]}")
    return {name: amax[name] / FP8_E4M3_MAX for name in projections(VISION)}


def main(argv=None):
    args = parse_args(argv)
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"no table images in {args.images}")
    table = json.loads(args.output.read_text()) if args.output.is_file() else {}
    table[scale_key(VISION)] = calibrate(args.checkpoint, images, args.device)
    args.output.write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
