# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the activation scales of the GPT-NeoX Japanese FP8 build.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.gpt_neox_japanese.calibrate_fp8_scales calibrate --model-dir <checkpoint>

The text is the validation split of Japanese Wikipedia (``range3/wiki40b-ja`` at
``DATASET_REVISION``, with the structure markers replaced by new lines): the first ``--length``
tokens of each of the first ``--samples`` articles with at least ``--length`` tokens, run through
the Transformers FP32 model. ``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration)
and stores ``input_quantizer.amax / 448`` of every projection of every decoder layer under the
model-config key (see ``quantization.scale_key``). The projections of the layers below
``FIRST_QUANTIZED_LAYER`` are stored as ``null`` and stay unquantized. Reading the text needs
``pyarrow``; calibration needs a GPU with room for the FP32 model.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FIRST_QUANTIZED_LAYER,
    FP8_E4M3_MAX,
    projections,
    scale_key,
)

DATASET = "range3/wiki40b-ja"
DATASET_REVISION = "9ceb37b7773d4e25acc49962aec3ae7dd2e8141b"
_MARKERS = re.compile(r"_START_ARTICLE_|_START_SECTION_|_START_PARAGRAPH_|_NEWLINE_")
_PROJECTION_NAME = re.compile(
    r"^gpt_neox_japanese\.(layers\.(\d+)\."
    r"(?:attention\.(?:query_key_value|dense)|mlp\.(?:dense_h_to_4h|dense_4h_to_h)))$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a Transformers module path, or None when it is not a projection."""
    match = _PROJECTION_NAME.match(module_name)
    return match.group(1) if match else None


def windows(articles, samples: int, length: int) -> list:
    """The first ``length`` token IDs of the first ``samples`` articles that are long enough."""
    chosen = []
    for ids in articles:
        if len(chosen) == samples:
            break
        if len(ids) >= length:
            chosen.append(list(ids[:length]))
    if len(chosen) < samples:
        raise ValueError(f"calibration text has {len(chosen)} articles of {length} tokens")
    return chosen


def load_articles(split: str = "validation") -> list[str]:
    """The articles of ``split``, with the structure markers replaced by new lines."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET, f"{split}.parquet", repo_type="dataset", revision=DATASET_REVISION
    )
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    return [_MARKERS.sub("\n", text).strip() for text in texts]


def mark_unquantized_layers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scales of the layers below ``FIRST_QUANTIZED_LAYER`` by None."""
    return {
        name: None if int(name.split(".")[1]) < FIRST_QUANTIZED_LAYER else value
        for name, value in scales.items()
    }


def calibrate(model_dir: Path, samples: int, length: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoTokenizer, GPTNeoXJapaneseForCausalLM

    from .model import resolve

    cfg = resolve(model_dir)
    key = scale_key(cfg)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    articles = (tokenizer(text).input_ids for text in load_articles("validation"))
    batches = windows(articles, samples, length)
    model = (
        GPTNeoXJapaneseForCausalLM.from_pretrained(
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
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    marked = mark_unquantized_layers(scales)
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
