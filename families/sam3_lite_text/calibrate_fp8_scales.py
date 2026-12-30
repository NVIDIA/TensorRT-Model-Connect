# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the static FP8 activation scales of the text encoder.

Not run by users and not imported by the build. It runs the PyTorch `Sam3LiteTextModel` text
encoder over calibration prompts, records with forward pre-hooks the largest absolute
input of every quantized projection (max calibration: the same statistic as the ModelOpt
`FP8_DEFAULT_CFG` max calibrator, without wrapping the model) and writes `scale = amax / 448`
per projection into `fp8_activation_scales.json`, keyed by the model fingerprint.

    python3 -m families.sam3_lite_text.calibrate_fp8_scales --model-dir <checkpoint>

Prompts: the 80 COCO object names, each also with an adjective and in a context phrase, plus
longer noun phrases, which covers the short prompts this segmentation model is used with. The
evaluation prompts of the pull request are not in this set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    QKV,
    attention_layers,
    module_name,
    projection_names,
    scale_key,
)

OBJECTS = (
    "person bicycle car motorcycle airplane bus train truck boat traffic light fire hydrant "
    "stop sign parking meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
    "backpack umbrella handbag tie suitcase frisbee skis snowboard sports ball kite baseball bat "
    "baseball glove skateboard surfboard tennis racket bottle wine glass cup fork knife spoon "
    "bowl banana apple sandwich orange broccoli carrot hot dog pizza donut cake chair couch "
    "potted plant bed dining table toilet tv laptop mouse remote keyboard cell phone microwave "
    "oven toaster sink refrigerator book clock vase scissors teddy bear hair drier toothbrush"
).split()
ADJECTIVES = ("small", "large", "red", "blue", "wooden", "metal", "old", "bright")
CONTEXTS = ("a {} on the street", "the {} in the room", "{} next to a wall", "two {} outdoors")
PHRASES = (
    "a group of people walking",
    "the left part of the building",
    "a plate with food on a table",
    "the front wheel of a parked bicycle",
    "an animal lying on the floor",
    "the window of a moving train",
    "a stack of books on a shelf",
    "the shadow under a parked car",
)


def calibration_prompts() -> list[str]:
    """Deterministic calibration prompts (the committed scales come from this list)."""
    prompts = list(OBJECTS)
    prompts += [f"{ADJECTIVES[i % len(ADJECTIVES)]} {name}" for i, name in enumerate(OBJECTS)]
    prompts += [CONTEXTS[i % len(CONTEXTS)].format(name) for i, name in enumerate(OBJECTS)]
    prompts += list(PHRASES)
    return list(dict.fromkeys(prompts))


def _projection_modules(text_config: dict) -> dict[str, str]:
    """Map every PyTorch linear module to the scale-file projection that owns its input."""
    mapping = {}
    for layer in attention_layers(text_config):
        for part in QKV:
            mapping[module_name(layer, f"self_attn.{part}")] = module_name(layer, "self_attn.qkv")
        for stem in ("self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
            mapping[module_name(layer, stem)] = module_name(layer, stem)
    return mapping


def measure_amax(model, processor, prompts, text_config, length: int) -> dict[str, float]:
    """Largest absolute projection input over the prompts, per scale-file projection."""
    import torch

    owner = _projection_modules(text_config)
    amax: dict[str, float] = {}
    handles = []

    def record(name):
        def hook(module, args):
            value = float(args[0].detach().abs().max())
            key = owner[name]
            amax[key] = max(amax.get(key, 0.0), value)

        return hook

    for name, module in model.named_modules():
        if name in owner:
            handles.append(module.register_forward_pre_hook(record(name)))
    if len(handles) != len(owner):
        raise RuntimeError(
            f"expected {len(owner)} text projections in the model, hooked {len(handles)}"
        )
    device = next(model.parameters()).device
    with torch.no_grad():
        for prompt in prompts:
            tokens = processor.tokenizer(
                prompt, padding="max_length", max_length=length, return_tensors="pt"
            )
            model.get_text_features(
                input_ids=tokens["input_ids"].to(device),
                attention_mask=tokens["attention_mask"].to(device),
            )
    for handle in handles:
        handle.remove()
    return amax


def scales_from_amax(amax: dict[str, float], text_config: dict) -> dict[str, float | None]:
    """Turn calibrated amax values into the stored scales, with the outlier rule applied."""
    scales: dict[str, float | None] = {}
    for module in projection_names(text_config):
        if module not in amax or not np.isfinite(amax[module]) or amax[module] <= 0:
            raise RuntimeError(f"calibration produced no activation range for {module!r}")
        scales[module] = amax[module] / FP8_E4M3_MAX
    for stem in ("self_attn.qkv", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
        same = {name: value for name, value in scales.items() if name.endswith(stem)}
        median = float(np.median([value for value in same.values() if value is not None]))
        for name, value in same.items():
            if value is not None and value > OUTLIER_RATIO * median:
                print(f"massive activation: {name} keeps the plan precision ({value:.4g})")
                scales[name] = None
    return scales


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    import torch
    from safetensors.numpy import load_file
    from transformers import Sam3LiteTextConfig, Sam3LiteTextModel, Sam3Processor

    config = Sam3LiteTextConfig.from_pretrained(args.model_dir, local_files_only=True).to_dict()
    text_config = config["text_config"]
    processor = Sam3Processor.from_pretrained(args.model_dir, local_files_only=True)
    model = Sam3LiteTextModel.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.to(args.device).eval()
    prompts = calibration_prompts()
    amax = measure_amax(model, processor, prompts, text_config, args.length)
    scales = scales_from_amax(amax, text_config)
    weights = load_file(str(Path(args.model_dir) / "model.safetensors"))
    key = scale_key(text_config, weights)
    path = args.output or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = scales
    path.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} activation scales for {key} from {len(prompts)} prompts to {path}")


if __name__ == "__main__":
    main()
