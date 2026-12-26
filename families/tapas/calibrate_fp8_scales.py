# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a TAPAS WTQ checkpoint.

Not used when building an engine. Run it once per model and commit the updated
``fp8_activation_scales.json``::

    python -m families.tapas.calibrate_fp8_scales --model-dir <checkpoint>

It reads the WikiTableQuestions training split (``bentrevett/wikitablequestions``, pinned
revision), shuffles the rows with a fixed seed and takes the first ``--sequences`` of them.
Each question and table is encoded by the Transformers ``TapasTokenizer`` of the
checkpoint, cut and padded to the engine length (512 tokens, rows that do not fit are
dropped), as the runtime does. The model runs in PyTorch (transformers
``TapasForQuestionAnswering``, float32, no TF32), and a forward pre-hook records
``max(abs(input))`` of every quantized projection; the stored scale is that maximum / 448
(the ModelOpt ``max`` statistic). Evaluation uses the validation split. Needs network
access, a GPU, ``transformers`` and the family ``requirements.txt`` (pandas).

A projection whose input scale is more than 20 times the median of the same projection kind
has a massive activation and is stored as ``null``: the build leaves it fp16 on purpose.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    module_names,
    projection_name,
    scale_key,
)

_DATASET = "bentrevett/wikitablequestions"
_DATASET_REVISION = "4e4db6979e08a2fd0f0f614befaf871cae9e7b1a"
_SEED = 0
_ENGINE_LENGTH = 512
_MAX_ROWS, _MAX_COLUMNS = 64, 32
_OUTLIER_RATIO = 20.0
_KIND = re.compile(r"^layer\.\d+\.")


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale above 20x the median of its projection kind by ``None``.

    Returns the table and the sorted names of the projections left unquantized.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_KIND.sub("", name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    for name, value in scales.items():
        table[name] = None if value > _OUTLIER_RATIO * median[_KIND.sub("", name)] else value
    return table, sorted(name for name, value in table.items() if value is None)


def wtq_rows(count: int, split: str = "train") -> list[dict]:
    """The first ``count`` rows (question, answers, table) of a pinned WTQ split after a shuffle.

    Only tables within the runtime limits are kept: at most 63 body rows (the header is row 0
    of the checkpoint's 64) and 32 columns.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        _DATASET,
        f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=_DATASET_REVISION,
    )
    rows = pq.read_table(path, columns=["question", "answers", "table"]).to_pylist()
    rows = [
        row
        for row in rows
        if len(row["table"]["rows"]) < _MAX_ROWS and len(row["table"]["header"]) <= _MAX_COLUMNS
    ]
    order = list(range(len(rows)))
    random.Random(_SEED).shuffle(order)
    return [rows[index] for index in order[:count]]


def encode(tokenizer, row: dict, length: int = _ENGINE_LENGTH):
    """The Transformers encoding of one WTQ row, padded to ``length`` tokens."""
    import pandas as pd

    table = pd.DataFrame(row["table"]["rows"], columns=row["table"]["header"]).astype(str)
    return tokenizer(
        table=table,
        queries=row["question"],
        padding="max_length",
        truncation=True,
        max_length=length,
        return_tensors="pt",
    )


def calibrate(model_dir: Path, sequences: int) -> None:
    """Record the projection input maxima and store the scales under the model-config key."""
    import torch
    from transformers import TapasForQuestionAnswering, TapasTokenizer

    from .config import read_config
    from .model import _open_torch_checkpoint

    model_dir = Path(model_dir)
    config = read_config(model_dir / "config.json")
    key = scale_key(config, _open_torch_checkpoint(model_dir))
    tokenizer = TapasTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = TapasForQuestionAnswering.from_pretrained(model_dir, local_files_only=True)
    model = model.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False

    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            amax[name] = max(amax.get(name, 0.0), float(inputs[0].detach().abs().max()))

        return record

    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is not None and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name))

    with torch.inference_mode():
        for row in wtq_rows(sequences):
            encoded = encode(tokenizer, row)
            model(**{name: value.cuda() for name, value in encoded.items()})

    expected = set(module_names(config.num_hidden_layers))
    if set(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(expected)}")
    table, excluded = split_outlier_scales(
        {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    )
    for name in excluded:
        print(f"leaving {name} unquantized: massive activation")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    order = {name: index for index, name in enumerate(module_names(config.num_hidden_layers))}
    stored[key] = dict(sorted(table.items(), key=lambda item: order[item[0]]))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table) - len(excluded)} scales ({len(excluded)} null) for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=512)
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.sequences)


if __name__ == "__main__":
    main()
