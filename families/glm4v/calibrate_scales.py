# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the static activation scales of the GLM-4.1V text decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.glm4v.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (BF16). A forward pre-hook on every
text decoder projection records the largest absolute input (the statistic of
ModelOpt ``FP8_DEFAULT_CFG`` max calibration); the vision encoder and the image
adapter are not calibrated. Each sample is one image (resized to the 224x224
profile), a user question in the checkpoint's chat template and a
teacher-forced answer, truncated to the 256-token profile, so the decoder sees
image rows, prompt rows and answer rows. The file stores ``amax / 448`` of
every projection; a scale more than 20 times the median of its projection kind
is stored as ``null`` (that projection stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, STEMS

OUTLIER_RATIO = 20.0
CAPACITY = 256
_PROJECTION = re.compile(
    r"language_model\.layers\.(\d+)\.(" + "|".join(re.escape(hf) for hf, _ in PROJECTIONS) + r")$"
)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for _, stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def projection_name(module_name: str) -> str | None:
    """``layer.N.<stem>`` of a text decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def prompt_text(tokenizer, question: str) -> str:
    """The checkpoint's chat template for one image and one question."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Record the projection input ranges over ``samples`` (``image``, ``prompt``, ``suffix``).

    Returns the stored entry (outliers as None) and the raw scales.
    """
    from PIL import Image
    import torch
    from transformers import (
        AutoTokenizer,
        Glm4vForConditionalGeneration,
        Glm4vImageProcessor,
        Glm4vProcessor,
        Glm4vVideoProcessor,
    )

    from .model import load_weights
    from .quantization import final_norm_head, scale_key

    processor = Glm4vProcessor(
        image_processor=Glm4vImageProcessor.from_pretrained(model_dir),
        tokenizer=AutoTokenizer.from_pretrained(model_dir),
        video_processor=Glm4vVideoProcessor.from_pretrained(model_dir),
    )
    model = (
        Glm4vForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    )
    amax: dict[str, float] = {}
    hooks = []
    for name, module in model.named_modules():
        key = projection_name(name)
        if key is None:
            continue

        def record(_module, args, key=key):
            value = float(args[0].detach().abs().amax().float())
            amax[key] = max(amax.get(key, 0.0), value)

        hooks.append(module.register_forward_pre_hook(record))
    with torch.inference_mode():
        for sample in samples:
            with Image.open(sample["image"]) as image:
                image = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            text = prompt_text(processor.tokenizer, sample["prompt"]) + sample["suffix"]
            inputs = processor(images=image, text=text, return_tensors="pt")
            ids = inputs["input_ids"][:, :CAPACITY].cuda()
            extra = {
                "pixel_values": inputs["pixel_values"].cuda().to(torch.bfloat16),
                "image_grid_thw": inputs["image_grid_thw"].cuda(),
            }
            if "mm_token_type_ids" in inputs:
                extra["mm_token_type_ids"] = inputs["mm_token_type_ids"][:, :CAPACITY].cuda()
            model(input_ids=ids, attention_mask=torch.ones_like(ids), **extra)
    for hook in hooks:
        hook.remove()
    config = model.config.to_dict()
    expected = config["text_config"]["num_hidden_layers"] * len(PROJECTIONS)
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {expected}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    del model
    norm = load_weights(model_dir)["model.language_model.norm.weight"]
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(config)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="JSONL with image (path), prompt and suffix per line",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
