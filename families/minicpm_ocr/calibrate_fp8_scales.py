# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the MiniCPM-OCR text decoder.

Not used when building an engine. Calibrate each supported checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.minicpm_ocr.calibrate_fp8_scales --model-dir <checkpoint> --images <directory>

The original checkpoint runs in PyTorch (FP32) under ModelOpt ``FP8_DEFAULT_CFG`` (max calibration; only the
decoder projections of the recipe are calibrated). Each image goes through the checkpoint's processor with the OCR
prompt and the model generates up to ``--max-new-tokens`` greedy tokens, so the decoder sees image rows, prompt rows
and the rows of its own answer. The file stores ``input_quantizer.amax / 448`` of every recipe projection; a scale
more than 20 times the median of its projection kind is stored as ``null`` (that projection stays unquantized).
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
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    MLP,
    final_norm_head,
    projection_names,
    scale_key,
)

OUTLIER_RATIO = 20.0
PROMPT = "Text Recognition:"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
_STEMS = (*LINEAR_ATTENTION, *FULL_ATTENTION, *MLP)
_PROJECTION = re.compile(
    r"(model\.language_model\.layers\.\d+\.(?:"
    + "|".join(re.escape(stem) for stem in _STEMS)
    + r"))$"
)


def projection_name(module_name: str) -> str | None:
    """The checkpoint name of a recipe projection module (``model.language_model.layers.N.<stem>``), else None."""
    match = _PROJECTION.search(module_name)
    return None if match is None else match.group(1)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for stem in _STEMS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def calibration_images(directory: Path, count: int) -> list[Path]:
    """The first ``count`` images of ``directory`` in name order."""
    images = sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"no calibration images in {directory}")
    return images[:count]


def calibrate(
    model_dir: Path, images: list[Path], max_new_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration over ``images``; return the stored entry (outliers as None) and the raw scales."""
    import modelopt.torch.quantization as mtq
    from PIL import Image
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from .checkpoint import Checkpoint, load_config

    config = load_config(model_dir)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32
    )
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for path in images:
                with Image.open(path) as image:
                    content = [{"type": "image"}, {"type": "text", "text": PROMPT}]
                    rendered = processor.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = processor(
                        text=[rendered], images=[image.convert("RGB")], return_tensors="pt"
                    )
                calibration_model.generate(
                    **inputs.to("cuda"), max_new_tokens=max_new_tokens, do_sample=False
                )

    # Only the recipe projections are calibrated; the vision tower, the merger and the LM head stay unquantized.
    quant_cfg = {
        **mtq.FP8_DEFAULT_CFG,
        "quant_cfg": [
            *mtq.FP8_DEFAULT_CFG["quant_cfg"],
            *(
                {"quantizer_name": name, "enable": False}
                for name in (
                    "*vision_tower*",
                    "*merger*",
                    "*lm_head*",
                    "*in_proj_a*",
                    "*in_proj_b*",
                )
            ),
        ],
    }
    model = mtq.quantize(model, quant_cfg, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        key = projection_name(name)
        if key is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[key] = float(amax) / FP8_E4M3_MAX
    expected = set(projection_names(config.text.layer_types))
    if set(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {len(expected)}")
    norm = Checkpoint(model_dir).tensor(
        "model.language_model.norm.weight", (config.text.hidden_size,)
    )
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(config.text)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--images", type=Path, required=True, help="directory of calibration document images"
    )
    parser.add_argument("--count", type=int, default=64, help="number of images (name order)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    entry, _ = calibrate(
        args.model_dir, calibration_images(args.images, args.count), args.max_new_tokens, args.out
    )
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
