# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of the Qianfan-OCR language model.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.qianfan_ocr.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (BF16) under ModelOpt ``FP8_DEFAULT_CFG``
(max calibration; only the language-model projections are calibrated). Each
sample is one image, a user prompt and a teacher-forced answer in the
checkpoint's chat template, so the language model sees image rows, prompt rows
and answer rows. The file stores ``input_quantizer.amax / 448`` of every
language-model projection; a scale more than 20 times the median of its
projection kind is stored as ``null`` (that projection stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, STEMS

OUTLIER_RATIO = 20.0
UNQUANTIZED = ("*vision_model*", "*mlp1*", "*lm_head*")
_PROJECTION = re.compile(
    r"language_model\.(?:model\.)?layers\.(\d+)\.("
    + "|".join(re.escape(hf) for hf, _ in PROJECTIONS)
    + r")$"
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
    """``layer.N.<stem>`` of a language-model projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def sample_inputs(processor, image, prompt: str, suffix: str):
    """Chat-template inputs of one image and prompt with ``suffix`` as the forced answer."""
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    answer = processor.tokenizer(suffix, add_special_tokens=False, return_tensors="pt").input_ids
    inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    return inputs


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration over ``samples`` (``image``, ``prompt``, ``suffix``).

    Returns the stored entry (outliers as None) and the raw scales.
    """
    import modelopt.torch.quantization as mtq
    from PIL import Image
    import torch
    from transformers import QianfanOCRForConditionalGeneration, QianfanOCRProcessor

    from .checkpoint import Checkpoint, load_config
    from .quantization import final_norm_head, scale_key

    config = load_config(model_dir)
    processor = QianfanOCRProcessor.from_pretrained(model_dir, local_files_only=True)
    model = (
        QianfanOCRForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                with Image.open(sample["image"]) as image:
                    inputs = sample_inputs(
                        processor, image.convert("RGB"), sample["prompt"], sample["suffix"]
                    ).to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                calibration_model(**inputs)

    # The vision transformer, the projector and the head stay unquantized while the
    # language model calibrates.
    quant_cfg = {
        **mtq.FP8_DEFAULT_CFG,
        "quant_cfg": [
            *mtq.FP8_DEFAULT_CFG["quant_cfg"],
            *({"quantizer_name": name, "enable": False} for name in UNQUANTIZED),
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
    expected = config.text.num_hidden_layers * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    with Checkpoint() as checkpoint:
        checkpoint.open(model_dir)
        norm = checkpoint.get("language_model.model.norm.weight")
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(config.text)] = entry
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
