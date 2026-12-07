# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales of the LLaVA-OneVision decoder.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.llava_onevision.calibrate_fp8_scales calibrate \
        --model-dir <original checkpoint> --images <directory of jpg images>

Each image is asked one of ``PROMPTS`` (in turn) through the checkpoint's chat template and
processor, and answered with greedy ``generate`` (``--max-new-tokens``), so the decoder sees
image tokens, prompt tokens and decode-time inputs; ``TEXT_PROMPTS`` add text-only requests.
ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) then gives ``input_quantizer.amax / 448`` of
every decoder projection, stored under the model-config key (see ``quantization.scale_key``).
A projection whose scale is more than ``OUTLIER_RATIO`` times the median of its kind is
stored as ``null`` and is not quantized. The committed scales come from the first 64 COCO
val2017 images (by image id); the family's evaluation used the next 100, so the two are
disjoint. Calibration needs a GPU.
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
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    TEXT,
    projections,
    scale_key,
)

PROMPTS = (
    "Describe this image in one sentence.",
    "What objects are in this image?",
    "What is the main color in this image? Answer with one word.",
    "Write a short caption for this picture.",
)
TEXT_PROMPTS = (
    "Explain in two sentences why the sky is blue.",
    "List three fruits that are red.",
    "Write one sentence about a city at night.",
    "What is twelve times seven?",
)
_PROJECTION_NAME = re.compile(
    r"^(?:model\.)?language_model\.(?:model\.)?layers\.(\d+)\."
    r"((?:self_attn\.[qkvo]_proj)|(?:mlp\.(?:gate|up|down)_proj))$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a Transformers decoder module path, or None for any other module."""
    match = _PROJECTION_NAME.match(module_name)
    return None if match is None else f"{TEXT}.layers.{match.group(1)}.{match.group(2)}"


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection by None.

    An outlier is a scale more than ``OUTLIER_RATIO`` times the median of its kind (the same
    projection in every layer): one 8-bit scale over such an input loses the other values.
    """
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        kind = {name: v for name, v in scales.items() if name.endswith(f".{stem}")}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, images: Path, count: int, max_new_tokens: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    from .config import ModelConfig

    cfg = ModelConfig.from_dir(Path(model_dir))
    key = scale_key(cfg)
    processor = AutoProcessor.from_pretrained(str(model_dir))
    paths = sorted(Path(images).glob("*.jpg"))[:count]
    if not paths:
        raise RuntimeError(f"no jpg images in {images}")
    requests = []
    for index, path in enumerate(paths):
        content = [{"type": "image"}, {"type": "text", "text": PROMPTS[index % len(PROMPTS)]}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True
        )
        with Image.open(path) as image:
            requests.append(
                processor(text=text, images=[image.convert("RGB")], return_tensors="pt")
            )
    for prompt in TEXT_PROMPTS:
        content = [{"type": "text", "text": prompt}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True
        )
        requests.append(processor(text=text, return_tensors="pt"))
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.float16, attn_implementation="eager"
    )
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Answer every calibration request once."""
        with torch.no_grad():
            for batch in requests:
                calibration_model.generate(
                    **batch.to("cuda"), do_sample=False, max_new_tokens=max_new_tokens
                )

    # Calibration observes the unquantized model; only the decoder projections are read back.
    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[internal] = float(amax) / FP8_E4M3_MAX
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:4]}")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(requests)} requests to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--count", type=int, default=64)
    run.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    calibrate(args.model_dir, args.images, args.count, args.max_new_tokens)


if __name__ == "__main__":
    main()
