# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Marigold appearance UNet.

Not used when building an engine. Run it once per checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.marigold.calibrate_fp8_scales \\
        --model-dir <marigold-iid-appearance-v1-1 checkpoint> --images <directory of photographs>

The tool loads the Diffusers pipeline in PyTorch (FP32), puts a forward pre-hook on every Conv2d
and Linear of the UNet that ``quantization.is_quantized`` selects, runs the pipeline on the
photographs at the native processing resolution (longer side 768, the image aspect kept) over
the whole step schedule and records ``max(abs(input))`` of each layer over all UNet calls. This
is the statistic ModelOpt's max calibration keeps. It stores ``amax / 448`` under
``quantization.SCALE_KEY``. It needs a GPU and ``diffusers``.

The photographs are the first ``--count`` JPEG files of the directory in name order; each run
uses its own seed for the starting noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, SCALE_KEY, is_quantized

_STEPS = (1, 4, 10)
_COUNT = 96
_SEED = 1000


def select_images(directory: Path, count: int) -> list[Path]:
    """The first ``count`` JPEG files of ``directory`` in name order."""
    images = sorted(path for path in directory.iterdir() if path.suffix.lower() in (".jpg", ".jpeg"))
    if count < 1 or len(images) < count:
        raise ValueError(f"need {count} JPEG images in {directory}, found {len(images)}")
    return images[:count]


def calibrate(model_dir: Path, images: list[Path], steps: tuple[int, ...]) -> dict[str, float]:
    """Record the layer input maxima over all images and step counts; return ``amax / 448``."""
    import torch
    from diffusers import MarigoldIntrinsicsPipeline
    from PIL import Image

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = MarigoldIntrinsicsPipeline.from_pretrained(
        model_dir, torch_dtype=torch.float32, use_safetensors=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    layers = {
        name: module
        for name, module in pipe.unet.named_modules()
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)) and is_quantized(name, module.weight.dim())
    }
    amax: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(_module, args) -> None:
            value = args[0].detach().abs().amax().float()
            amax[name] = value if name not in amax else torch.maximum(amax[name], value)

        return hook

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in layers.items()]
    try:
        with torch.inference_mode():
            for index, path in enumerate(images):
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                for count in steps:
                    pipe(
                        image=rgb,
                        num_inference_steps=count,
                        generator=torch.Generator("cuda").manual_seed(_SEED + index),
                        output_type="pt",
                    )
                if index % 16 == 0:
                    print(f"calibrated image {index + 1}/{len(images)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(amax) != set(layers):
        raise RuntimeError(f"{len(set(layers) - set(amax))} quantized layers never ran during calibration")
    scales = {name: float(value) / FP8_E4M3_MAX for name, value in amax.items()}
    if not all(0 < scale < float("inf") for scale in scales.values()):
        raise RuntimeError("calibration produced a zero or non-finite activation scale")
    return dict(sorted(scales.items()))


def main() -> None:
    """Parse the command line, calibrate and write the scale table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--count", type=int, default=_COUNT)
    parser.add_argument("--steps", type=int, nargs="+", default=list(_STEPS))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME)
    args = parser.parse_args()
    scales = calibrate(args.model_dir, select_images(args.images, args.count), tuple(args.steps))
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    table[SCALE_KEY] = scales
    args.output.write_text(json.dumps(dict(sorted(table.items())), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {SCALE_KEY!r} to {args.output}")


if __name__ == "__main__":
    main()
