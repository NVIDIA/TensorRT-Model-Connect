# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales of the SAM3 text encoder.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.sam3.calibrate_fp8_scales calibrate \
        --model-dir <original facebook/sam3 checkpoint>

``calibrate`` loads the model in PyTorch (Transformers ``Sam3Model``, float32), runs ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) over text prompts with the model's own tokenizer (padded
to the 32-token context the engine uses), and stores ``input_quantizer.amax / 448`` of every
quantized projection under the model-config key (see ``quantization.scale_key``). The prompts
are the 80 COCO object names, each also with an adjective and with a context phrase, and
a list of longer noun phrases, the kind of open-vocabulary prompt the family serves
(``calibration_prompts``). The text encoder does not see the image, so no image is needed.
Needs a GPU, ``transformers`` with SAM3 and ``nvidia-modelopt``.

A projection whose input scale is more than 20 times the median of the same projection in
the other blocks has a massive activation and is not quantized: its entry is stored as
``null``, so the build leaves it in its default precision on purpose, while a projection that
is missing from the file is an error. The quantized modules are listed in
``quantization.TEXT_PROJECTIONS``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    projection_names,
    scale_key,
    text_module,
)

_OUTLIER_RATIO = 20.0
_TEXT_NAME = re.compile(
    r"(?:^|\.)text_encoder\.text_model\.encoder\.layers\.(\d+)\."
    r"(self_attn\.(?:q_proj|k_proj|v_proj|out_proj)|mlp\.(?:fc1|fc2))$"
)
_QKV_PARTS = ("q_proj", "k_proj", "v_proj")
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)  # fmt: skip
ADJECTIVES = (
    "red", "blue", "green", "white", "black", "yellow", "brown", "small", "large", "old",
    "wooden", "striped",
)  # fmt: skip
CONTEXTS = ("in the background", "on the left", "next to a person", "on a table")
# Longer noun phrases (the supported prompts are open-vocabulary phrases).
PHRASES = (
    "yellow school bus", "person wearing a hat", "black cat on a sofa", "man riding a horse",
    "woman holding an umbrella", "tall building", "green traffic light", "small boat on the water",
    "player holding a racket", "slice of pizza", "cup of coffee", "open laptop", "baby elephant",
    "flock of birds", "street sign", "parked motorcycle", "kitchen sink", "bunch of bananas",
    "leather handbag", "child on a skateboard", "surfer on a wave", "flying kite",
    "stack of books", "potted plant on a table", "toy teddy bear", "bowl of fruit",
    "pair of scissors", "wall clock", "vase with flowers", "skier in red", "cow in a field",
    "airplane on the runway", "train at the station", "sandwich on a plate", "chocolate cake",
    "donut with sprinkles", "microwave oven", "bed with pillows", "tennis player", "road sign",
)  # fmt: skip


def calibration_prompts() -> list[str]:
    """The calibration prompts: names, adjective + name, name + context, and noun phrases."""
    prompts = list(COCO_CLASSES)
    for index, name in enumerate(COCO_CLASSES):
        prompts.append(f"{ADJECTIVES[index % len(ADJECTIVES)]} {name}")
        prompts.append(f"{name} {CONTEXTS[index % len(CONTEXTS)]}")
    return prompts + list(PHRASES)


def projection_name(module_name: str) -> str | None:
    """Scale-file name of a PyTorch module path, or None when it is not a quantized projection.

    q, k and v of one block share the name of the fused ``qkv`` module.
    """
    match = _TEXT_NAME.search(module_name)
    if match is None:
        return None
    layer, stem = int(match.group(1)), match.group(2)
    head, _, leaf = stem.rpartition(".")
    if leaf in _QKV_PARTS:
        stem = f"{head}.qkv"
    return text_module(layer, stem)


def _stem(name: str) -> str:
    """The projection stem of a scale-file name."""
    return name.split(".layers.", 1)[1].split(".", 1)[1]


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a projection far above the median of its kind by ``None``.

    Returns the table (``None`` marks an unquantized projection) and the sorted names of
    the projections left unquantized.
    """
    by_stem: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_stem.setdefault(_stem(name), []).append(value)
    median = {stem: statistics.median(values) for stem, values in by_stem.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[_stem(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def calibrate(model_dir: Path) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import Sam3Model, Sam3Processor

    from .config import ModelConfig
    from .model import _Sam3Model

    config = ModelConfig.from_dir(model_dir)
    # The loader the build uses, so the key (config and weight sums) matches at build time.
    text_weights = _Sam3Model().load_weights(str(model_dir), config)
    sam3_cfg = config.raw["_sam3_config"]
    key = scale_key(sam3_cfg, text_weights)
    del text_weights

    tokenizer = Sam3Processor.from_pretrained(str(model_dir)).tokenizer
    prompts = calibration_prompts()
    model = Sam3Model.from_pretrained(str(model_dir), torch_dtype=torch.float32).cuda().eval()

    def forward_loop(_) -> None:
        """Every prompt through the text encoder once, in batches of 16."""
        with torch.no_grad():
            for start in range(0, len(prompts), 16):
                batch = tokenizer(
                    prompts[start : start + 16],
                    padding="max_length",
                    max_length=sam3_cfg["text_max_position_embeddings"],
                    return_tensors="pt",
                )
                model.get_text_features(
                    input_ids=batch["input_ids"].cuda(),
                    attention_mask=batch["attention_mask"].cuda(),
                    return_dict=True,
                )

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    amax: dict[str, list[float]] = {}
    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is None or not hasattr(module, "input_quantizer"):
            continue
        value = module.input_quantizer.amax
        if value is not None and float(value) > 0:
            amax.setdefault(name, []).append(float(value))
    scales = {name: max(values) / FP8_E4M3_MAX for name, values in amax.items()}
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projection_names(sam3_cfg))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    table, excluded = split_outlier_scales(scales)
    if excluded:
        print(f"massive activations, left unquantized (null): {excluded}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} scales ({len(excluded)} null) for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    calibrate(args.model_dir)


if __name__ == "__main__":
    main()
