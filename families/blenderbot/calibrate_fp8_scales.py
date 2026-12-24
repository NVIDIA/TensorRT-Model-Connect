# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the activation scales of the Blenderbot FP8 encoder build.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.blenderbot.calibrate_fp8_scales calibrate --model-dir <original Blenderbot checkpoint>

The text is the training split of WikiText-2 (``Salesforce/wikitext``, ``wikitext-2-raw-v1``
at ``DATASET_REVISION``); the family's evaluation uses its test split, so the two are
disjoint. ``--samples`` paragraphs, evenly spaced over the text and each cut to its first
``--length`` - 1 tokens plus the end-of-sequence token (the encoder input format), run through
the Transformers FP32 encoder. ``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max
calibration) and stores ``input_quantizer.amax / 448`` of every quantizable projection under
the model-config key (see ``quantization.scale_key``). A projection whose scale is more
than ``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and is not
quantized. Reading the text needs ``pyarrow``; calibration needs a GPU.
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
_PROJECTION_NAME = re.compile(
    r"^model\.encoder\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj)|fc1|fc2)$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def paragraphs(texts: list[str], samples: int) -> list[str]:
    """``samples`` paragraphs (longer than 200 characters, no headings), evenly spaced."""
    import numpy as np

    kept = [
        text.strip()
        for text in texts
        if len(text.strip()) > 200 and not text.strip().startswith("=")
    ]
    if len(kept) < samples:
        raise ValueError(f"calibration text has {len(kept)} paragraphs, fewer than {samples}")
    return [kept[int(index)] for index in np.linspace(0, len(kept) - 1, samples).astype(int)]


def load_text(split: str = "train") -> list[str]:
    """The raw WikiText-2 rows of ``split``."""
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
    return [text for path in files for text in pq.read_table(path).column("text").to_pylist()]


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection (``OUTLIER_RATIO`` x its kind's median) by None."""
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        pattern = re.compile(rf"model\.encoder\.layers\.\d+\.{re.escape(stem)}")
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
    from transformers import AutoTokenizer, BlenderbotForConditionalGeneration

    config = json.loads((model_dir / "config.json").read_text())
    key = scale_key(config)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    eos = config["eos_token_id"]
    batches = [
        tokenizer(text, add_special_tokens=False).input_ids[: length - 1] + [eos]
        for text in paragraphs(load_text("train"), samples)
    ]
    model = (
        BlenderbotForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.float32)
        .cuda()
        .eval()
    )

    def forward_loop(encoder) -> None:
        """Run every calibration paragraph through the encoder once."""
        with torch.no_grad():
            for ids in batches:
                encoder(input_ids=torch.as_tensor(ids, dtype=torch.long)[None].cuda())

    # Only the encoder is built, so only the encoder is calibrated.
    encoder = mtq.quantize(model.get_encoder(), mtq.FP8_DEFAULT_CFG, forward_loop)
    scales: dict[str, float] = {}
    for name, module in encoder.named_modules():
        internal = projection_name("model.encoder." + name)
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
    print(f"wrote {len(marked)} entries for {key!r} from {len(batches)} paragraphs to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--samples", type=int, default=512)
    run.add_argument("--length", type=int, default=64)
    args = parser.parse_args()
    calibrate(args.model_dir, args.samples, args.length)


if __name__ == "__main__":
    main()
