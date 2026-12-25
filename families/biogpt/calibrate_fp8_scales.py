# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the activation scales of the BioGPT FP8 build.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.biogpt.calibrate_fp8_scales calibrate --model-dir <original BioGPT checkpoint>

The text is the training split of WikiText-2 (``Salesforce/wikitext``, ``wikitext-2-raw-v1``
at ``DATASET_REVISION``); the family's evaluation uses its test split, so the two are
disjoint. ``--samples`` windows of ``--length`` tokens, evenly spaced over the first
``TEXT_CHARACTERS`` characters of the tokenized text, run through the Transformers FP32 model. ``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max
calibration) and stores ``input_quantizer.amax / 448`` of every quantizable projection under
the model-config key (see ``quantization.scale_key``). A projection whose scale is more
than ``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and is not
quantized. Reading the text needs ``pyarrow``, the tokenizer ``sacremoses``; calibration needs
a GPU.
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

DATASET = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
# The Moses tokenizer is slow; this prefix of the training text gives about 200k tokens.
TEXT_CHARACTERS = 1_000_000
_PROJECTION_NAME = re.compile(r"^biogpt\.layers\.\d+\.(?:self_attn\.out_proj|fc2)$")


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def windows(token_ids, samples: int, length: int) -> list:
    """``samples`` windows of ``length`` tokens, evenly spaced over ``token_ids``."""
    import numpy as np

    if len(token_ids) < length:
        raise ValueError(f"calibration text has {len(token_ids)} tokens, fewer than {length}")
    starts = np.linspace(0, len(token_ids) - length, samples).astype(int)
    return [token_ids[start : start + length] for start in starts]


def load_text(split: str = "train") -> str:
    """The raw WikiText-2 text of ``split``."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=["wikitext-2-raw-v1/*"],
        )
    )
    files = sorted((root / "wikitext-2-raw-v1").glob(f"{split}-*.parquet"))
    if not files:
        raise RuntimeError(f"{DATASET} has no wikitext-2-raw-v1 {split} split")
    return "".join(
        text for path in files for text in pq.read_table(path).column("text").to_pylist()
    )


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection (``OUTLIER_RATIO`` x its kind's median) by None."""
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        pattern = re.compile(rf"biogpt\.layers\.\d+\.{re.escape(stem)}")
        kind = {name: value for name, value in scales.items() if pattern.fullmatch(name)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, samples: int, length: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoTokenizer, BioGptForCausalLM

    config = json.loads((model_dir / "config.json").read_text())
    key = scale_key(config)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    text = load_text("train")[:TEXT_CHARACTERS]
    ids = tokenizer(text, add_special_tokens=False, return_tensors="np").input_ids[0]
    batches = windows(ids, samples, length)
    # Eager attention, as the family's E2E reference runs the model.
    model = (
        BioGptForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.float32, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        """Run every calibration window through the model once."""
        with torch.no_grad():
            for ids in batches:
                calibration_model(torch.as_tensor(ids, dtype=torch.long)[None].cuda())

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
    expected = set(projections(config))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(batches)} windows to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--samples", type=int, default=256)
    run.add_argument("--length", type=int, default=256)
    args = parser.parse_args()
    calibrate(args.model_dir, args.samples, args.length)


if __name__ == "__main__":
    main()
