# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of the Video-LLaVA decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.video_llava.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (BF16) under ModelOpt ``FP8_DEFAULT_CFG``
(max calibration; only the decoder projections are calibrated). Each sample is
one image or eight ordered video frames, a user question and a teacher-forced
answer (a news passage) in the checkpoint's prompt format, cut to 3072 tokens,
so the decoder sees media rows, prompt rows and answer rows. The file stores
``input_quantizer.amax / 448`` of every decoder projection; a scale more than
20 times the median of its projection kind is stored as ``null`` (that
projection stays BF16).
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
    PROJECTIONS,
    STEMS,
    final_norm_head,
    scale_key,
)

OUTLIER_RATIO = 20.0
MAX_TOKENS = 3072
UNQUANTIZED = ("*image_tower*", "*video_tower*", "*multi_modal_projector*", "*lm_head*")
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
    """``layer.N.<stem>`` of a decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration over ``samples`` (``image`` or ``frames``, ``prompt``, ``suffix``).

    Returns the stored entry (outliers as None) and the raw scales.
    """
    import modelopt.torch.quantization as mtq
    import numpy as np
    from PIL import Image
    import torch
    from transformers import VideoLlavaForConditionalGeneration, VideoLlavaProcessor

    from .checkpoint import TEXT, CheckpointWeights, expected_shapes
    from .config import ModelConfig

    processor = VideoLlavaProcessor.from_pretrained(model_dir)
    model = (
        VideoLlavaForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16)
        .cuda()
        .eval()
    )

    def rgb(path):
        with Image.open(path) as image:
            return image.convert("RGB")

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                if "image" in sample:
                    marker, media = "<image>", {"images": [rgb(sample["image"])]}
                else:
                    frames = np.stack([np.asarray(rgb(path)) for path in sample["frames"]])
                    marker, media = "<video>", {"videos": [frames]}
                inputs = processor(
                    text=f"USER: {marker}\n{sample['prompt']} ASSISTANT:",
                    **media,
                    return_tensors="pt",
                )
                suffix = processor.tokenizer(
                    " " + sample["suffix"], add_special_tokens=False, return_tensors="pt"
                ).input_ids
                ids = torch.cat([inputs["input_ids"], suffix], dim=1)[:, :MAX_TOKENS].cuda()
                pixels = {
                    name: value.cuda().to(torch.bfloat16)
                    for name, value in inputs.items()
                    if name.startswith("pixel_values")
                }
                calibration_model(input_ids=ids, attention_mask=torch.ones_like(ids), **pixels)

    # The CLIP towers, the projector and the head stay unquantized while the decoder calibrates.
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
    config = ModelConfig.from_dir(model_dir)
    expected = config.text.num_hidden_layers * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    with CheckpointWeights(model_dir, expected_shapes(config)) as weights:
        norm = np.asarray(weights[f"{TEXT}.norm.weight"])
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
        help="JSONL with image (a path) or frames (8 paths), prompt and suffix per line",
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
