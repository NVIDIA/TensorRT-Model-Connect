# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the PaddleOCR-VL vision encoder.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.paddleocr_vl.calibrate_fp8_scales --model-dir <checkpoint> \\
        --images <png> [<png> ...]

The original checkpoint runs in PyTorch (float32) on each image at the default
560 x 280 profile with the question ``OCR:``. A forward pre-hook on every projection
of ``quantization.PROJECTIONS`` records ``max(abs(input))``, the statistic of ModelOpt
``FP8_DEFAULT_CFG`` (max calibration); the file stores ``amax / 448``. A scale more
than 20 times the median of its projection kind is stored as ``null`` (that
projection stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    PREFIX,
    PROJECTIONS,
    identity_head,
    projection_names,
    scale_key,
)

OUTLIER_RATIO = 20.0
_PROJECTION = re.compile(
    r"(?:^|\.)vision_model\.encoder\.layers\.(\d+)\.("
    + "|".join(re.escape(stem) for stem in PROJECTIONS)
    + r")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a vision encoder projection module, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"{PREFIX}.{match.group(1)}.{match.group(2)}"


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def calibrate(model_dir: Path, images: list[Path], question: str = "OCR:"):
    """Vision forward of ``images`` under max-abs hooks; returns (key, stored entry, raw scales)."""
    import torch
    from PIL import Image
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    torch.backends.cuda.matmul.allow_tf32 = False
    config = AutoConfig.from_pretrained(model_dir)
    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    amax: dict[str, float] = {}
    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is None or not isinstance(module, torch.nn.Linear):
            continue

        def hook(_, inputs, name=name):
            value = float(inputs[0].detach().abs().amax())
            amax[name] = max(amax.get(name, 0.0), value)

        module.register_forward_pre_hook(hook)
    text = processor.apply_chat_template(
        [dict(role="user", content=[dict(type="image"), dict(type="text", text=question)])],
        add_generation_prompt=True,
    )
    with torch.no_grad():
        for path in images:
            page = Image.open(path).convert("RGB")
            inputs = processor(text=text, images=page, return_tensors="pt").to("cuda")
            model.model.get_image_features(
                pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]
            )
    expected = set(projection_names(config.vision_config.num_hidden_layers))
    if set(amax) != expected or any(value <= 0 for value in amax.values()):
        raise RuntimeError("PaddleOCR-VL calibration left a vision projection without activations")
    raw = {name: value / FP8_E4M3_MAX for name, value in sorted(amax.items())}
    with safe_open(str(Path(model_dir) / "model.safetensors"), framework="pt") as handle:
        norm = handle.get_tensor(IDENTITY_TENSOR).float().numpy()
    entry = {"identity_head": identity_head(norm), "scales": drop_outliers(raw)}
    return scale_key(config.vision_config), entry, raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--question", default="OCR:")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    key, entry, raw = calibrate(args.model_dir, args.images, args.question)
    table = json.loads(args.out.read_text()) if args.out.is_file() else {}
    table[key] = entry
    args.out.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    dropped = sorted(name for name, value in entry["scales"].items() if value is None)
    print(f"{key}: {len(raw)} projections, unquantized outliers: {dropped}")


if __name__ == "__main__":
    main()
