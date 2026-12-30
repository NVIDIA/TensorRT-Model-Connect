# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the Granite Vision 4.1 decoder activation scales.

Users never run this. It loads the original checkpoint in Transformers (FP32),
wraps it with ModelOpt ``FP8_DEFAULT_CFG`` (max calibration; quantizers only
observe during calibration),
answers questions about real photos (the prompt and 32 greedy tokens each) and
writes ``input_quantizer.amax / 448`` of every decoder projection to
``fp8_activation_scales.json``.

    python -m families.granite4_vision.calibrate_scales --model-dir <checkpoint> --images <dir>

The image directory holds JPEG photos (for example ImageNet validation
images); the first ``--count`` files in name order are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LANGUAGE,
    PROJECTIONS,
    final_norm_head,
    projection_names,
    scale_key,
)

# A projection whose input range is this many times the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
QUESTIONS = (
    "Describe this image.",
    "What is in the picture?",
    "What colors do you see in the image?",
    "Write a short caption for this image.",
    "Where could this photo have been taken?",
    "List the objects you can see.",
)


def scale_name(module_name: str) -> str | None:
    """``model.language_model.layers.3.mlp.up_proj`` -> ``layers.3.mlp.up_proj``; else None."""
    if not module_name.startswith(LANGUAGE + "layers."):
        return None
    layer, _, stem = module_name.removeprefix(LANGUAGE + "layers.").partition(".")
    if not layer.isdigit() or stem not in PROJECTIONS:
        return None
    return f"layers.{layer}.{stem}"


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` times the median of its kind with ``None``."""
    result: dict[str, float | None] = dict(scales)
    for stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def image_files(directory: Path, count: int, offset: int = 0) -> list[Path]:
    files = sorted(path for path in directory.iterdir() if path.suffix.lower() in (".jpg", ".jpeg"))
    if len(files) < offset + count:
        raise ValueError(f"{directory} has fewer than {offset + count} JPEG images")
    return files[offset : offset + count]


def calibrate(model_dir: Path, images: list[Path], new_tokens: int) -> dict[str, float]:
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import Granite4VisionForConditionalGeneration, Granite4VisionProcessor

    processor = Granite4VisionProcessor.from_pretrained(model_dir, local_files_only=True)
    model = (
        Granite4VisionForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
    )

    def forward_loop(_):
        for index, path in enumerate(images):
            question = QUESTIONS[index % len(QUESTIONS)]
            text = processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": question}],
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            with Image.open(path) as image:
                inputs = processor(
                    text=text, images=image.convert("RGB").resize((384, 384)), return_tensors="pt"
                ).to("cuda")
            model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)

    with torch.no_grad():
        mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        key = scale_name(name)
        if key is None:
            continue
        amax = module.input_quantizer.amax
        if amax is None:
            raise RuntimeError(f"ModelOpt recorded no input range for {key}")
        scales[key] = float(amax.float().max()) / FP8_E4M3_MAX
    return scales, model.config.text_config.to_dict()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="directory of JPEG photos")
    parser.add_argument("--count", type=int, default=128, help="number of photos")
    parser.add_argument("--new-tokens", type=int, default=32, help="greedy tokens per photo")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)

    from .model import load_weights

    norm = load_weights(args.model_dir)[LANGUAGE + "norm.weight"]
    scales, text_config = calibrate(
        args.model_dir, image_files(args.images, args.count), args.new_tokens
    )
    missing = sorted(set(projection_names(text_config["num_hidden_layers"])) - set(scales))
    if missing:
        raise RuntimeError(f"calibration missed {len(missing)} projections, first {missing[:4]}")
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[scale_key(text_config)] = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(mark_outliers(scales).items())),
    }
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales from {args.count} photos to {args.output}")


if __name__ == "__main__":
    main()
