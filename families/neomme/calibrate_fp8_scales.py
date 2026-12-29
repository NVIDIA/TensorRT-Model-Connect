# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the NeoMME MLP down projections.

Not used when building an engine. Calibrate a model config and commit the updated
``fp8_activation_scales.json``::

    python -m families.neomme.calibrate_fp8_scales calibrate \
        --model-dir <original NeoMME checkpoint> --images <page images> --prompts <prompts.jsonl>

``calibrate`` loads the original model in PyTorch (Transformers ``NeoMMEForMaskedLM``, float32)
and runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) while it encodes every page image (the
reference processor, downscaled until the page fits ``--max-sequence-length`` tokens, as the
runtime does), every prompt (``<doc>`` + text, cut to the same length) and every prompt again
with 15% of its tokens replaced by ``<mask>`` (the masked-LM input). It stores
``input_quantizer.amax / 448`` of every projection in ``quantization.LAYER_PROJECTIONS`` under
the model config key (``quantization.scale_key``). A projection whose scale is more than
``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and stays unquantized.
The committed table used the first 42 training pages of each of FUNSD (``nielsr/funsd``) and
CORD-v2 (``naver-clova-ix/cord-v2``), and 150 samples of the code, math and stem splits of
``nvidia/Nemotron-Post-Training-Dataset-v1`` (one JSON object per line with a ``messages``
list). Needs a GPU, ``transformers`` with NeoMME and ``nvidia-modelopt``.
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

MASK_FRACTION = 0.15
_PROJECTION_NAME = re.compile(
    r"^model\.(layers\.\d+\.(?:" + "|".join(re.escape(s) for s in LAYER_PROJECTIONS) + r"))$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a recipe projection."""
    match = _PROJECTION_NAME.match(module_name)
    return match.group(1) if match else None


def prompt_text(row: dict) -> str:
    """The text of one prompt row: its message contents joined by newlines."""
    return "\n".join(
        m["content"] for m in row["messages"] if m.get("content") and m["content"] != "-"
    )


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace scales above ``OUTLIER_RATIO`` x the median of their kind by None."""
    result: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith(f".{stem}")}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def _image_inputs(processor, image, max_sequence_length: int):
    """Processor inputs of one page, downscaled until it fits the sequence budget."""
    scale = 1.0
    for _ in range(100):
        page = image
        if scale < 1.0:
            size = (max(32, int(image.width * scale)), max(32, int(image.height * scale)))
            page = image.resize(size)
        inputs = processor(images=[page], return_tensors="pt")
        if inputs["input_ids"].shape[1] <= max_sequence_length:
            return inputs
        scale *= 0.93
    raise RuntimeError("page does not fit the sequence budget")


def calibrate(
    model_dir: Path,
    images: Path,
    prompts: Path,
    max_sequence_length: int,
    out_table: Path | None = None,
) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import numpy as np
    import torch
    from PIL import Image
    from transformers import NeoMMEForMaskedLM, NeoMMEProcessor

    from .config import load_model_config

    cfg = load_model_config(model_dir)
    key = scale_key(cfg)
    processor = NeoMMEProcessor.from_pretrained(str(model_dir))
    model = (
        NeoMMEForMaskedLM.from_pretrained(
            str(model_dir), dtype=torch.float32, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    pages = sorted(p for p in images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rows = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines() if line]
    if not pages or not rows:
        raise RuntimeError(f"no calibration data: {len(pages)} pages, {len(rows)} prompts")
    mask_id = processor.tokenizer.mask_token_id
    rng = np.random.default_rng(0)

    def forward_loop(calibration_model) -> None:
        """Encode every page, every prompt and every masked prompt once."""
        with torch.no_grad():
            for path in pages:
                inputs = _image_inputs(
                    processor, Image.open(path).convert("RGB"), max_sequence_length
                )
                calibration_model(**{k: v.cuda() for k, v in inputs.items()})
            for row in rows:
                ids = processor(text=["<doc>" + prompt_text(row)], return_tensors="pt")[
                    "input_ids"
                ][:, :max_sequence_length]
                calibration_model(input_ids=ids.cuda())
                count = max(1, int((ids.shape[1] - 1) * MASK_FRACTION))
                picked = rng.choice(np.arange(1, ids.shape[1]), size=count, replace=False)
                masked = ids.clone()
                masked[0, torch.from_numpy(picked)] = mask_id
                calibration_model(input_ids=masked.cuda())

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
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:5]}")
    table_scales = mark_outliers(scales)
    outliers = sorted(name for name, value in table_scales.items() if value is None)
    print(f"outlier projections stored as null ({len(outliers)}): {outliers}")

    path = out_table or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(table_scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table_scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--prompts", type=Path, required=True)
    run.add_argument("--max-sequence-length", type=int, default=512)
    run.add_argument("--out-table", type=Path, default=None)
    args = parser.parse_args()
    calibrate(args.model_dir, args.images, args.prompts, args.max_sequence_length, args.out_table)


if __name__ == "__main__":
    main()
