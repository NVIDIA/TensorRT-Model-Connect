# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the PP-OCRv6 medium detector.

Not used when building an engine. Render calibration pages, calibrate, and commit the
updated ``fp8_activation_scales.json``::

    python -m families.pp_ocrv6_medium_det.calibrate_fp8_scales render --out pages
    python -m families.pp_ocrv6_medium_det.calibrate_fp8_scales calibrate \
        --model-dir <PP-OCRv6_medium_det_safetensors snapshot> --images pages

``render`` draws synthetic text pages with PIL (random words and numbers in the TrueType
fonts found under ``/usr/share/fonts``, 1 to 8 words per line, sizes 14 to 64 px, dark on
light or light on dark, some frames and blur, eight page sizes); no data set is downloaded.
``calibrate`` runs the Transformers FP32 model with its image processor over the pages and
stores ``max(abs(input)) / 448`` of every quantized convolution (the max-calibration
statistic of ModelOpt ``FP8_DEFAULT_CFG``) under the checkpoint key
(``quantization.scale_key``). It needs a GPU and the Transformers version of
``tests/requirements.txt``.

A scale below the smallest normal fp16 value (an input that is almost zero) is stored as
``null`` and that convolution stays fp16. No outlier rule is applied: with all 90
convolutions quantized the boxes match the FP32 model (see the README).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    FP16_MIN_NORMAL,
    conv_names,
    scale_key,
)

_SIZES = ((960, 960), (960, 720), (720, 960), (960, 544), (1280, 960), (800, 1100), (1400, 400))


def null_tiny_scales(scales):
    """Replace a scale below the smallest normal fp16 value by ``None``."""
    table = {name: (None if value < FP16_MIN_NORMAL else value) for name, value in scales.items()}
    return table, sorted(name for name, value in table.items() if value is None)


def render_pages(out: Path, count: int, seed: int = 1218) -> None:
    """Write ``count`` synthetic text pages to ``out``."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fonts = []
    for path in sorted(glob.glob("/usr/share/fonts/truetype/**/*.ttf", recursive=True)):
        try:  # bitmap-only fonts (color emoji) have no scalable sizes
            ImageFont.truetype(path, 20)
        except OSError:
            continue
        fonts.append(path)
    if not fonts:
        raise RuntimeError("no TrueType fonts under /usr/share/fonts")
    letters = "abcdefghijklmnopqrstuvwxyz"

    def word():
        kind = rng.random()
        if kind < 0.15:
            return str(rng.randint(0, 99999))
        text = "".join(rng.choice(letters) for _ in range(rng.randint(2, 9)))
        return text.upper() if kind < 0.25 else text.capitalize() if kind < 0.45 else text

    def shade(dark):
        low, high = (0, 80) if dark else (185, 255)
        return tuple(rng.randint(low, high) for _ in range(3))

    for index in range(count):
        width, height = rng.choice(_SIZES)
        inverted = rng.random() >= 0.8
        page = Image.new("RGB", (width, height), shade(inverted))
        draw = ImageDraw.Draw(page)
        y = rng.randint(5, 40)
        while y < height - 30:
            font = ImageFont.truetype(rng.choice(fonts), rng.randint(14, 64))
            x = rng.randint(5, width // 3)
            draw.text(
                (x, y),
                " ".join(word() for _ in range(rng.randint(1, 8))),
                font=font,
                fill=shade(not inverted),
            )
            if rng.random() < 0.25:
                frame = [x - 4, y - 4, x + rng.randint(50, 300), y + rng.randint(20, 80)]
                draw.rectangle(frame, outline=shade(not inverted))
            y += font.size + rng.randint(4, 60)
        if rng.random() < 0.3:
            page = page.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
        page.save(out / f"page_{index:03d}.png")
    print(f"wrote {count} pages to {out}")


def calibrate(model_dir: Path, images: Path) -> None:
    """Store the input scale of every quantized convolution under the checkpoint key."""
    import torch
    from PIL import Image
    from safetensors.numpy import load_file
    from transformers import AutoImageProcessor, PPOCRV6MediumDetForObjectDetection

    pages = sorted(images.glob("*.png"))
    if not pages:
        raise RuntimeError(f"no pages in {images}; run the render command first")
    names = conv_names()
    key = scale_key(load_file(str(model_dir / "model.safetensors")))
    model = PPOCRV6MediumDetForObjectDetection.from_pretrained(model_dir, local_files_only=True)
    model = model.float().eval().cuda()
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    modules = dict(model.named_modules())
    amax = {}

    def hook(name):
        def record(_module, inputs):
            value = float(inputs[0].detach().abs().amax())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    with torch.inference_mode():
        for page in pages:
            pixels = processor(images=Image.open(page).convert("RGB"), return_tensors="pt")
            model(pixel_values=pixels["pixel_values"].cuda())
    for handle in handles:
        handle.remove()
    if set(amax) != set(names):
        raise RuntimeError(f"calibration missed {sorted(set(names) - set(amax))}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    table, excluded = null_tiny_scales(scales)
    if excluded:
        print(f"left in fp16 (null): {excluded}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} scales ({len(excluded)} null) for {key!r} from {len(pages)} pages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render")
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--count", type=int, default=64)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "render":
        render_pages(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images)


if __name__ == "__main__":
    main()
