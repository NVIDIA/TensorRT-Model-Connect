# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an XLM-RoBERTa-XL model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.xlm_roberta_xl.calibrate_fp8_scales fetch --out texts.json
    python -m families.xlm_roberta_xl.calibrate_fp8_scales calibrate \
        --model-dir <original checkpoint> --texts texts.json

``fetch`` downloads multilingual sentences (``papluca/language-identification``, 20
languages) and English Wikipedia paragraphs (``Salesforce/wikitext``, wikitext-2) and writes
a ``calibration`` list (train splits) and an ``evaluation`` list (test splits). ``calibrate``
loads the model in PyTorch, runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the
calibration texts (tokenized with the checkpoint ``tokenizer.json``, at most ``--max-tokens``
tokens), and stores ``input_quantizer.amax / 448`` of every encoder projection under the
model-config key (see ``quantization.scale_key``). A projection whose scale is more than
``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and stays unquantized.
``fetch`` needs network access; ``calibrate`` needs a GPU.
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

_PROJECTION_NAME = re.compile(
    r"^(?:roberta\.)?(encoder\.layer\.\d+\.(?:attention\.self\.(?:query|key|value)"
    r"|attention\.output\.dense|intermediate\.dense|output\.dense))$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    match = _PROJECTION_NAME.match(module_name)
    return "roberta." + match.group(1) if match else None


def fetch_texts(out: Path, sentences: int, paragraphs: int) -> None:
    """Write calibration (train) and evaluation (test) texts as JSON."""
    import csv
    import urllib.parse
    import urllib.request

    from huggingface_hub import hf_hub_download

    def languages(split: str) -> list[str]:
        path = hf_hub_download(
            "papluca/language-identification", f"{split}.csv", repo_type="dataset"
        )
        with open(path, newline="", encoding="utf-8") as handle:
            return [row["text"] for row in csv.DictReader(handle)][:sentences]

    def wiki(split: str) -> list[str]:
        """Long wikitext-2 paragraphs, read through the dataset viewer rows API."""
        found: list[str] = []
        offset = 0
        while len(found) < paragraphs:
            query = urllib.parse.urlencode(
                {
                    "dataset": "Salesforce/wikitext",
                    "config": "wikitext-2-raw-v1",
                    "split": split,
                    "offset": offset,
                    "length": 100,
                }
            )
            with urllib.request.urlopen(
                f"https://datasets-server.huggingface.co/rows?{query}"
            ) as page:
                rows = json.load(page)["rows"]
            if not rows:
                break
            for row in rows:
                line = row["row"]["text"].strip()
                if len(line) > 600 and not line.startswith("="):
                    found.append(line)
            offset += len(rows)
        return found[:paragraphs]

    data = {
        "calibration": languages("train") + wiki("train"),
        "evaluation": languages("test") + wiki("test"),
    }
    out.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    print({key: len(value) for key, value in data.items()})


def encode(tokenizer, text: str, max_tokens: int) -> list[int]:
    """Token IDs with BOS and EOS, cut to ``max_tokens`` (EOS kept)."""
    ids = tokenizer.encode(text).ids
    if len(ids) > max_tokens:
        ids = ids[: max_tokens - 1] + ids[-1:]
    return ids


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


def calibrate(model_dir: Path, texts: Path, max_tokens: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from tokenizers import Tokenizer
    from transformers import XLMRobertaXLModel

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    key = scale_key(config)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    samples = json.loads(texts.read_text(encoding="utf-8"))["calibration"]
    model = (
        XLMRobertaXLModel.from_pretrained(
            str(model_dir),
            dtype=torch.float32,
            attn_implementation="eager",
            add_pooling_layer=False,
        )
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        """Run every calibration text through the model once."""
        with torch.no_grad():
            for text in samples:
                ids = torch.tensor([encode(tokenizer, text, max_tokens)], device="cuda")
                calibration_model(input_ids=ids)

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    skipped: list[str] = []
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            skipped.append(name)
            continue
        scales[internal] = float(amax) / FP8_E4M3_MAX
    if skipped:
        print(f"no activation amax: {len(skipped)} projections, e.g. {skipped[:3]}")
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(config))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers kept unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--sentences", type=int, default=384)
    fetch.add_argument("--paragraphs", type=int, default=128)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--texts", type=Path, required=True)
    run.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_texts(args.out, args.sentences, args.paragraphs)
    else:
        calibrate(args.model_dir, args.texts, args.max_tokens)


if __name__ == "__main__":
    main()
