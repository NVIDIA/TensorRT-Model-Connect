# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the OmniGen v1 transformer projections.

Not used when building an engine. Run it once and commit the updated
``fp8_activation_scales.json``::

    python -m families.omnigen.calibrate_fp8_scales \\
        --model-dir <OmniGen-v1-diffusers checkpoint> --images <directory of photographs>

The tool loads the Diffusers pipeline in BF16, puts a forward pre-hook on every projection that
``quantization.is_quantized`` selects, runs editing requests (one photograph each, resized to
512x512, with the instructions in ``PROMPTS`` in turn) with text and image guidance over the
whole step schedule and records ``max(abs(input))`` of each projection over all calls and
guidance branches. It stores ``amax / 448`` under ``quantization.SCALE_KEY``. It needs a GPU and
``diffusers``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, SCALE_KEY, is_quantized

PROMPTS = (
    "Make <img><|image_1|></img> look like a watercolor painting.",
    "Change the season in <img><|image_1|></img> to winter with snow on the ground.",
    "Turn <img><|image_1|></img> into a black and white photograph.",
    "Add a rainbow to the sky in <img><|image_1|></img>.",
    "Make the scene in <img><|image_1|></img> look like it is at night.",
    "Replace the background of <img><|image_1|></img> with a sandy beach.",
    "Make <img><|image_1|></img> look like an oil painting with thick brush strokes.",
    "Remove the people from <img><|image_1|></img>.",
)
_COUNT = 24
_STEPS = 30
_SEED = 1000
_SIZE = 512


def select_images(directory: Path, count: int) -> list[Path]:
    """The first ``count`` JPEG files of ``directory`` in name order."""
    images = sorted(path for path in directory.iterdir() if path.suffix.lower() in (".jpg", ".jpeg"))
    if count < 1 or len(images) < count:
        raise ValueError(f"need {count} JPEG images in {directory}, found {len(images)}")
    return images[:count]


def calibrate(model_dir: Path, images: list[Path], steps: int) -> dict[str, float]:
    """Record the projection input maxima over all requests; return ``amax / 448``."""
    import torch
    from diffusers import AutoencoderKL, OmniGenPipeline
    from PIL import Image

    vae = AutoencoderKL.from_pretrained(model_dir / "vae", torch_dtype=torch.float32)
    pipe = OmniGenPipeline.from_pretrained(model_dir, vae=vae, torch_dtype=torch.bfloat16)
    pipe.transformer.to(dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    layers = {
        name: module
        for name, module in pipe.transformer.named_modules()
        if isinstance(module, torch.nn.Linear) and is_quantized(name)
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
                    rgb = image.convert("RGB").resize((_SIZE, _SIZE), Image.Resampling.BICUBIC)
                pipe(
                    prompt=PROMPTS[index % len(PROMPTS)], input_images=[rgb], height=_SIZE, width=_SIZE,
                    num_inference_steps=steps, guidance_scale=2.5, img_guidance_scale=1.6,
                    generator=torch.Generator("cuda").manual_seed(_SEED + index), output_type="latent",
                )
                print(f"calibrated request {index + 1}/{len(images)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(amax) != set(layers):
        raise RuntimeError(f"{len(set(layers) - set(amax))} projections never ran during calibration")
    scales = {name: float(value) / FP8_E4M3_MAX for name, value in amax.items()}
    if not all(0 < scale < float("inf") for scale in scales.values()):
        raise RuntimeError("calibration produced a zero or non-finite activation scale")
    return dict(sorted(scales.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--count", type=int, default=_COUNT)
    parser.add_argument("--steps", type=int, default=_STEPS)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME)
    args = parser.parse_args()
    scales = calibrate(args.model_dir, select_images(args.images, args.count), args.steps)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    table[SCALE_KEY] = scales
    args.output.write_text(json.dumps(dict(sorted(table.items())), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {SCALE_KEY!r} to {args.output}")


if __name__ == "__main__":
    main()
