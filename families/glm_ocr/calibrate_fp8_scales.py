# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the GLM-OCR decoder projections.

Not used when building an engine. Calibrate a checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.glm_ocr.calibrate_fp8_scales calibrate \
        --model-dir <BF16 zai-org/GLM-OCR checkpoint> --pages <directory of page images>

``calibrate`` loads the BF16 model in PyTorch (Transformers ``GlmOcrForConditionalGeneration``),
generates the greedy transcription of every calibration page (``Text Recognition:``, up to 512
tokens), then runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) with each page teacher-forced
over its prompt and its transcription, and stores ``input_quantizer.amax / 448`` of every
quantized decoder projection (``quantization.PROJECTIONS``) under the checkpoint key
(``quantization.scale_key``). The committed table used the first 64 pages (in dataset order,
saved as PNG) of the FUNSD training split (Hugging Face dataset ``nielsr/funsd``, revision
``7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5``); the evaluation pages come from its test split.
Needs a GPU, ``transformers`` with GLM-OCR and ``nvidia-modelopt``.

A projection whose input scale is more than 20 times the median of the same projection in the
other layers has a massive activation and is stored as ``null``: the build keeps it in BF16.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    projection_names,
    scale_key,
)

_OUTLIER_RATIO = 20.0
PROMPT = "Text Recognition:"
MAX_NEW_TOKENS = 512


def _kind(name: str) -> str:
    return re.sub(r"\.\d+\.", ".N.", name)


def scale_table(amax: dict[str, float | None], num_layers: int) -> tuple[dict, list[str]]:
    """Input scales (``amax / 448``) of the quantized projections, outliers as ``None``.

    ``amax`` maps PyTorch module names (``model.language_model.layers.N.<projection>``) to the
    ModelOpt input amax; other modules are ignored. Returns the table and the nulled names.
    """
    names = projection_names(num_layers)
    missing = [name for name in names if amax.get(name) is None]
    if missing:
        raise RuntimeError(f"calibration has no input amax for {missing[0]}")
    scales = {name: float(amax[name]) / FP8_E4M3_MAX for name in names}
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_kind(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[_kind(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def store(key: str, table: dict) -> Path:
    """Write ``table`` under ``key`` in the committed scale file."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    return path


def calibrate(model_dir: Path, pages: Path, count: int) -> None:
    """Generate the transcriptions, run ModelOpt max calibration and store the scales."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import AutoProcessor, GlmOcrForConditionalGeneration

    from .checkpoint import Checkpoint, load_config

    config = load_config(model_dir)
    key = scale_key(config, Checkpoint(model_dir, config))
    processor = AutoProcessor.from_pretrained(model_dir)
    model = GlmOcrForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    samples = []
    for path in sorted(pages.glob("*.png"))[:count]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.open(path).convert("RGB")},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        extra = generated[:, inputs["input_ids"].shape[1] :]
        inputs = dict(inputs)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
        inputs["mm_token_type_ids"] = torch.cat(
            [
                inputs["mm_token_type_ids"],
                torch.zeros_like(extra, dtype=inputs["mm_token_type_ids"].dtype),
            ],
            1,
        )
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        samples.append(inputs)
    if not samples:
        raise RuntimeError(f"no .png page in {pages}")

    cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    # Only the decoder layers the engines build are calibrated (not the vision tower or the
    # multi-token prediction layer that follows them).
    cfg["quant_cfg"].append({"quantizer_name": "*visual*", "enable": False})
    cfg["quant_cfg"].append(
        {"quantizer_name": f"*layers.{config.text.num_hidden_layers}.*", "enable": False}
    )

    def forward_loop(quantized):
        with torch.inference_mode():
            for inputs in samples:
                quantized(**inputs)

    mtq.quantize(model, cfg, forward_loop=forward_loop)
    wanted = set(projection_names(config.text.num_hidden_layers))
    amax = {}
    for name, module in model.named_modules():
        quantizer = getattr(module, "input_quantizer", None)
        if name in wanted and quantizer is not None and quantizer.amax is not None:
            amax[name] = float(quantizer.amax.float().max())
    table, excluded = scale_table(amax, config.text.num_hidden_layers)
    if excluded:
        print(f"massive activations, left in BF16 (null): {excluded}")
    path = store(key, table)
    print(f"wrote {len(table)} scales ({len(excluded)} null) for {key!r} to {path}")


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
