# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the static activation scales of the Idefics2 decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.idefics2.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (FP16) under ModelOpt ``FP8_DEFAULT_CFG``
(max calibration; only the decoder projections are calibrated). Each sample is
one image, a raw prompt after the image (the family's ``<image>`` + prompt
input) and a teacher-forced answer, cut to the 512-token profile, so the
decoder sees image rows, prompt rows and answer rows. The file stores
``input_quantizer.amax / 448`` of every decoder projection; a scale more than 20
times the median of its projection kind is stored as ``null`` (that projection
stays unquantized). NVFP4 builds use the same amax.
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
    projection_name,
    scale_key,
)

OUTLIER_RATIO = 20.0
CAPACITY = 512
# The family builds square images of at most 378 pixels; calibration resizes to that profile.
CROP = 378
UNQUANTIZED = ("*vision_model*", "*connector*", "*lm_head*")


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


def sample_inputs(processor, sample: dict):
    """Token ids and pixels of one sample: the image resized to 378 x 378, ``<image>`` +
    prompt, then the answer, cut to 512 tokens."""
    import torch
    from PIL import Image

    with Image.open(sample["image"]) as image:
        inputs = processor(
            text="<image>" + sample["prompt"],
            images=image.convert("RGB").resize((CROP, CROP)),
            return_tensors="pt",
        )
    suffix = processor.tokenizer(
        " " + sample["suffix"], add_special_tokens=False, return_tensors="pt"
    ).input_ids
    ids = torch.cat([inputs["input_ids"], suffix], dim=1)[:, :CAPACITY]
    return ids, inputs["pixel_values"], inputs["pixel_attention_mask"]


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration over ``samples`` (``image``, ``prompt``, ``suffix``).

    Returns the stored entry (outliers as None) and the raw scales.
    """
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import Idefics2ForConditionalGeneration, Idefics2Processor

    processor = Idefics2Processor.from_pretrained(model_dir, use_fast=False)
    model = (
        Idefics2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float16)
        .cuda()
        .eval()
    )
    config = model.config.to_dict()

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                ids, pixels, pixel_mask = sample_inputs(processor, sample)
                calibration_model(
                    input_ids=ids.cuda(),
                    attention_mask=torch.ones_like(ids).cuda(),
                    pixel_values=pixels.cuda().to(torch.float16),
                    pixel_attention_mask=pixel_mask.cuda(),
                )

    # The SigLIP tower, the connector and the head stay unquantized while the decoder calibrates.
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
    expected = config["text_config"]["num_hidden_layers"] * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    norm = model.model.text_model.norm.weight.detach().float().cpu().numpy()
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
