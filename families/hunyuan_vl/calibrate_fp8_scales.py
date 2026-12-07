# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the HunYuanVL decoder projections.

Not used when building an engine. Calibrate a checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.hunyuan_vl.calibrate_fp8_scales calibrate \
        --model-dir <BF16 tencent/HunyuanOCR checkpoint> --pages <directory of page images>

``calibrate`` loads the BF16 model in PyTorch (Transformers ``HunYuanVLForConditionalGeneration``),
generates the greedy transcription of every calibration page (``Extract all text from the
image.``, up to ``MAX_NEW_TOKENS``), then runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) with
each page teacher-forced over its prompt and its transcription, and stores
``input_quantizer.amax / 448`` of every decoder projection under the model-config key
(``quantization.scale_key``). The committed table used the first 64 pages (in dataset order,
saved as PNG) of the FUNSD training split (Hugging Face dataset ``nielsr/funsd``, revision
``7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5``); the evaluation pages come from its test split.
A projection whose input scale is more than ``OUTLIER_RATIO`` times the median of the same
projection in the other layers is stored as ``null`` and is not quantized. Needs a GPU.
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
    projections,
    scale_key,
)

PROMPT = "Extract all text from the image."
MAX_NEW_TOKENS = 512
_PROJECTION_NAME = re.compile(
    r"^model\.(?:language_model\.)?layers\.(\d+)\."
    r"((?:self_attn\.[qkvo]_proj)|(?:mlp\.(?:gate|up|down)_proj))$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a Transformers decoder module path, or None for any other module."""
    match = _PROJECTION_NAME.match(module_name)
    return None if match is None else f"model.layers.{match.group(1)}.{match.group(2)}"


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


def calibrate(model_dir: Path, pages: Path, count: int) -> None:
    """Generate the transcriptions, run ModelOpt max calibration and store the scales."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

    from .config import ModelConfig

    cfg = ModelConfig.from_dir(Path(model_dir))
    key = scale_key(cfg)
    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = HunYuanVLForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="eager"
    )
    model = model.to("cuda").eval()
    samples = []
    for path in sorted(Path(pages).glob("*.png"))[:count]:
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image = Image.open(path).convert("RGB")
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        text = processor.decode(
            generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False
        )
        # Teacher-forced over the prompt and its transcription.
        samples.append(processor(text=[prompt + text], images=[image], return_tensors="pt"))
    if not samples:
        raise RuntimeError(f"no .png page in {pages}")

    def forward_loop(quantized) -> None:
        with torch.inference_mode():
            for inputs in samples:
                quantized(**inputs.to("cuda"))

    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop=forward_loop)
    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        quantizer = getattr(module, "input_quantizer", None)
        if internal is not None and quantizer is not None and quantizer.amax is not None:
            scales[internal] = float(quantizer.amax.float().max()) / FP8_E4M3_MAX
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
    print(f"wrote {len(marked)} entries for {key!r} from {len(samples)} pages to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--pages", type=Path, required=True)
    run.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    calibrate(args.model_dir, args.pages, args.count)


if __name__ == "__main__":
    main()
