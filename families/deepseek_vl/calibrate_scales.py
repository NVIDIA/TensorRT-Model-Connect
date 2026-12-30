# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the DeepSeek-VL FP8 activation scales.

Users never run this. It loads the original checkpoint in Transformers (FP32),
wraps the language decoder with ModelOpt ``FP8_DEFAULT_CFG`` (max calibration),
answers questions about real images with greedy generation (the prompt and the
generated tokens both pass through the decoder) and writes
``input_quantizer.amax / 448`` of every decoder projection to
``fp8_activation_scales.json``. The vision encoder and aligner stay
unquantized and are not wrapped.

    python -m families.deepseek_vl.calibrate_scales --model-dir <checkpoint> --images <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    final_norm_head,
    scale_key,
)

# A projection whose input range is this many times the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
QUESTIONS = (
    "Describe this image in detail.",
    "What is the main object in this picture?",
    "What colors do you see in the image?",
    "Is there any text in this image? What does it say?",
    "Where could this photo have been taken?",
    "How many objects are in the image? List them.",
    "What is happening in this scene?",
    "Write a short caption for this image.",
)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def scale_name(module_name: str) -> str | None:
    """``model.language_model.layers.3.mlp.up_proj`` -> ``layers.3.mlp.up_proj``; others -> None."""
    marker = "language_model.layers."
    if marker not in module_name:
        return None
    tail = module_name.split(marker, 1)[1]
    layer, _, stem = tail.partition(".")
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
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    selected = files[offset:offset + count]
    if len(selected) < count:
        raise ValueError(f"{directory} has fewer than {offset + count} images")
    return selected


def calibrate(model_dir: Path, images: list[Path], max_new_tokens: int) -> dict[str, float]:
    import modelopt.torch.quantization as mtq
    from PIL import Image
    import torch
    from transformers import AutoProcessor, DeepseekVLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = DeepseekVLForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).to("cuda").eval()

    def forward_loop(_):
        for index, path in enumerate(images):
            question = QUESTIONS[index % len(QUESTIONS)]
            rendered = processor.tokenizer.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
                tokenize=False, add_generation_prompt=True,
            )
            with Image.open(path) as source:
                inputs = processor(text=rendered, images=source.convert("RGB"), return_tensors="pt").to("cuda")
            model.generate(
                **inputs, do_sample=False, max_new_tokens=max_new_tokens,
                eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
            )

    language = model.model.language_model
    with torch.inference_mode(False), torch.no_grad():
        mtq.quantize(language, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales = {}
    for name, module in language.named_modules():
        key = scale_name("model.language_model." + name)
        if key is None:
            continue
        amax = module.input_quantizer.amax
        if amax is None:
            raise RuntimeError(f"ModelOpt recorded no input range for {key}")
        scales[key] = float(amax.float().max()) / FP8_E4M3_MAX
    return scales


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="directory of calibration images")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME)
    args = parser.parse_args(argv)

    from safetensors import safe_open

    from .config import Config
    from .quantization import projection_names
    from .weights import TEXT_PREFIX

    config = Config.from_dir(args.model_dir)
    with safe_open(args.model_dir / "model.safetensors", framework="np") as source:
        norm = source.get_tensor(TEXT_PREFIX + "norm.weight")
    scales = calibrate(args.model_dir, image_files(args.images, args.count), args.max_new_tokens)
    missing = sorted(set(projection_names(config.text)) - set(scales))
    if missing:
        raise RuntimeError(f"calibration missed {len(missing)} projections, first {missing[:4]}")
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[scale_key(config.text)] = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(mark_outliers(scales).items())),
    }
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales to {args.output}")


if __name__ == "__main__":
    main()
