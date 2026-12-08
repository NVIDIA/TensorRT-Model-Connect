# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an EmbeddingGemma2 checkpoint.

Not used when building an engine. Calibrate each supported checkpoint once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.embeddinggemma2.calibrate_fp8_scales fetch --out texts.jsonl
    python -m families.embeddinggemma2.calibrate_fp8_scales calibrate \\
        --model-dir <original BF16 checkpoint> --texts texts.jsonl

``fetch`` writes questions and Wikipedia passages of ``sentence-transformers/natural-questions``
(network access). ``calibrate`` runs the pinned official model of ``requirements.txt`` in bf16
on a GPU with the query and document prefixes of the runtime, applies ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) and stores ``input_quantizer.amax / 448`` for every
projection of the recipe under the checkpoint key (see ``quantization.scale_key``). A scale
above ``OUTLIER_RATIO`` times the median of its projection kind is stored as ``null`` and
that projection stays unquantized.
"""

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    projection_names,
    scale_key,
)

OUTLIER_RATIO = 20.0
PREFIXES = {
    "query": "task: search result | query: ",
    "document": "title: none | text: ",
    "default": "",
}
_DATASET = "sentence-transformers/natural-questions"
_PAGE = 100
_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset={dataset}"
    "&config=default&split=train&offset={offset}&length={length}"
)
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(stem) for stem in PROJECTIONS) + r")$"
)


def _get_rows(url):
    """GET one page of rows, waiting out rate limits and server errors."""
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                return json.load(response)["rows"]
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("rows API kept failing")


def fetch_texts(out, count, offset):
    """Write ``count`` questions (query role) and their passages (document role) as JSONL."""
    rows = []
    while len(rows) < 2 * count:
        page = _get_rows(_ROWS_URL.format(dataset=_DATASET, offset=offset, length=_PAGE))
        if not page:
            break
        offset += _PAGE
        for item in page:
            rows.append({"role": "query", "text": item["row"]["query"]})
            rows.append({"role": "document", "text": item["row"]["answer"]})
    rows = rows[: 2 * count]
    out.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} texts to {out}")


def split_outliers(scales, ratio=OUTLIER_RATIO):
    """Replace a scale above ``ratio`` times the median of its projection kind by ``None``."""
    import numpy as np

    result = dict(scales)
    for stem in PROJECTIONS:
        names = [name for name in scales if name.endswith("." + stem)]
        if not names:
            continue
        median = float(np.median([scales[name] for name in names]))
        for name in names:
            if scales[name] > ratio * median:
                result[name] = None
    return result


def calibrate(model_dir, texts, max_tokens):
    """Run ModelOpt FP8 calibration on the BF16 model and store the scales under its key."""
    import modelopt.torch.quantization as mtq
    import torch
    from tokenizers import Tokenizer
    from transformers.models.embedding_gemma2.configuration_embedding_gemma2 import (
        EmbeddingGemma2Config,
    )
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
        EmbeddingGemma2Model,
    )

    from .config import Config
    from .weights import load_weights

    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config = Config.from_dict(raw)
    key = scale_key(config, load_weights(model_dir, config))
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_tokens)
    rows = [json.loads(line) for line in texts.read_text(encoding="utf-8").splitlines() if line]
    raw["vision_config"] = raw["audio_config"] = None
    model = (
        EmbeddingGemma2Model.from_pretrained(
            model_dir,
            config=EmbeddingGemma2Config.from_dict(raw),
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model):
        """Feed every calibration text through the model once."""
        with torch.no_grad():
            for row in rows:
                ids = tokenizer.encode(PREFIXES[row["role"]] + row["text"]).ids
                tokens = torch.tensor([ids], device="cuda")
                calibration_model(input_ids=tokens, attention_mask=torch.ones_like(tokens))

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        match = _PROJECTION_NAME.search(name)
        if match is None or "language_model" not in name:
            continue
        amax = getattr(getattr(module, "input_quantizer", None), "amax", None)
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[f"layers.{match.group(1)}.{match.group(2)}"] = float(amax) / FP8_E4M3_MAX
    if set(scales) != set(projection_names(config)):
        raise RuntimeError(f"calibrated {len(scales)} projections, expected all of the recipe")
    scales = split_outliers(scales)
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    skipped = sorted(name for name, value in scales.items() if value is None)
    print(f"wrote {len(scales)} scales for {key!r} to {path}; left unquantized: {skipped}")


def main():
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=256)
    fetch.add_argument("--offset", type=int, default=0)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--texts", type=Path, required=True)
    run.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_texts(args.out, args.count, args.offset)
    else:
        calibrate(args.model_dir, args.texts, args.max_tokens)


if __name__ == "__main__":
    main()
