# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of the InstructBLIP Flan-T5 model.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.instructblip.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (FP32) under ModelOpt ``FP8_DEFAULT_CFG``
(max calibration; only the T5 projections of the recipe are calibrated). Each
sample is one image and one instruction; the model generates ``--new-tokens``
greedy tokens, so the decoder sees answer rows. The file stores
``input_quantizer.amax / 448`` of every projection in ``PROJECTIONS``; a scale
more than 20 times the median of its projection kind is stored as ``null``
(that projection stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    PROJECTIONS,
    identity,
    module_names,
    scale_key,
)

OUTLIER_RATIO = 20.0
UNQUANTIZED = ("*vision_model*", "*qformer*", "*language_projection*", "*lm_head*")


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.rsplit(".", 1)[0] == stem}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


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
    from transformers import AutoProcessor, InstructBlipForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    model = (
        InstructBlipForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32)
        .cuda()
        .eval()
    )
    text = model.config.text_config.to_dict()

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                with Image.open(sample["image"]) as image:
                    inputs = processor(
                        images=image.convert("RGB"), text=sample["prompt"], return_tensors="pt"
                    ).to("cuda")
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
    modules = dict(model.named_modules())
    scales = {}
    for name, module_name in module_names(text).items():
        module = modules.get(module_name)
        amax = getattr(getattr(module, "input_quantizer", None), "amax", None)
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{module_name} has no calibrated activation amax")
        scales[name] = float(amax) / FP8_E4M3_MAX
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
    nulls = [name for name, value in entry["scales"].items() if value is None]
    print(f"wrote {len(entry['scales'])} scales ({len(nulls)} outliers: {nulls}) to {args.out}")


if __name__ == "__main__":
    main()
