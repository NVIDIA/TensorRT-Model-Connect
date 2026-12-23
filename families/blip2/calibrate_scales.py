# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of the BLIP-2 OPT decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.blip2.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (FP16) under ModelOpt ``FP8_DEFAULT_CFG``
(max calibration; only the OPT decoder projections are calibrated). Each sample
is one image and one prompt (a caption prefix or a question); the model
generates ``--new-tokens`` greedy tokens, so the decoder sees image rows, prompt
rows and answer rows. The file stores ``input_quantizer.amax / 448`` of every
decoder projection; a scale more than 20 times the median of its projection
kind is stored as ``null`` (that projection stays unquantized).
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
    PROJECTIONS,
    STEMS,
    identity,
    scale_key,
)

OUTLIER_RATIO = 20.0
UNQUANTIZED = ("*vision_model*", "*qformer*", "*language_projection*", "*lm_head*")
_PROJECTION = re.compile(
    r"decoder\.layers\.(\d+)\.(" + "|".join(re.escape(hf) for hf, _ in PROJECTIONS) + r")$"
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
    """``layer.N.<stem>`` of an OPT decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def calibrate(
    model_dir: Path, samples: list[dict], new_tokens: int = 24, out: Path | None = None
) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration over ``samples`` (``image`` path and ``prompt``).

    Returns the stored entry (outliers as None) and the raw scales.
    """
    import modelopt.torch.quantization as mtq
    from PIL import Image
    from safetensors import safe_open
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    config = AutoConfig.from_pretrained(model_dir).to_dict()
    text = config["text_config"]
    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    model = (
        AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float16).cuda().eval()
    )

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                with Image.open(sample["image"]) as image:
                    inputs = processor(
                        images=image.convert("RGB"), text=sample["prompt"], return_tensors="pt"
                    ).to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
                calibration_model.generate(
                    **inputs, do_sample=False, num_beams=1, max_new_tokens=new_tokens
                )

    # The ViT, the Q-Former, the projection and the head stay unquantized.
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
    expected = text["num_hidden_layers"] * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(model_dir / index[IDENTITY_TENSOR]), framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(IDENTITY_TENSOR).float().numpy()
    entry = {
        "identity": identity(tensor),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(text)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--samples", type=Path, required=True, help="JSONL with image (path) and prompt per line"
    )
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples, args.new_tokens, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
