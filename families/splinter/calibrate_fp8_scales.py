# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a Splinter checkpoint.

Not used when building an engine. Run it once per model and commit the updated
``fp8_activation_scales.json``::

    python -m families.splinter.calibrate_fp8_scales --model-dir <checkpoint>

It reads the SQuAD v1.1 training split (``rajpurkar/squad``, pinned revision), shuffles the
rows with a fixed seed and takes the first ``--sequences`` of them. Each one is tokenized
with the checkpoint's cased WordPiece vocabulary as ``[CLS] question [SEP] context [SEP]``
in one segment (the engine takes token type 0 only) and cut to a length: half of the rows
to at most 64 tokens (the default engine profile), the other half to at most 512 (the
checkpoint's position limit), so static scales also cover long requests. The model runs in
PyTorch (transformers ``SplinterModel``, float32, no TF32), and a forward pre-hook records
``max(abs(input))`` of every quantized projection; the stored scale is that maximum / 448
(the ModelOpt ``max`` statistic). Evaluation uses the validation split. Needs network
access, a GPU and ``transformers``.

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

_DATASET = "rajpurkar/squad"
_DATASET_FILE = "plain_text/train-00000-of-00001.parquet"
_DATASET_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"
_SEED = 0
_SHORT, _LONG = 64, 512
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


def frame(question_ids: list[int], context_ids: list[int], length: int, cls: int, sep: int):
    """``[CLS] question [SEP] context [SEP]`` cut to ``length`` tokens, keeping the last ``[SEP]``."""
    ids = [cls, *question_ids, sep, *context_ids, sep]
    return ids if len(ids) <= length else ids[: length - 1] + [sep]


def squad_rows(count: int, split_file: str = _DATASET_FILE) -> list[tuple[str, str]]:
    """The first ``count`` (question, context) pairs of a pinned SQuAD split after a seeded shuffle."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(_DATASET, split_file, repo_type="dataset", revision=_DATASET_REVISION)
    table = pq.read_table(path, columns=["question", "context"]).to_pydict()
    order = list(range(len(table["question"])))
    random.Random(_SEED).shuffle(order)
    return [(table["question"][index], table["context"][index]) for index in order[:count]]


def calibration_ids(tokenizer, rows: list[tuple[str, str]]) -> list[list[int]]:
    """Token IDs of the calibration rows: even rows cut to 64 tokens, odd rows to 512."""
    result = []
    for index, (question, context) in enumerate(rows):
        result.append(
            frame(
                tokenizer.encode(question, add_special_tokens=False),
                tokenizer.encode(context, add_special_tokens=False),
                _SHORT if index % 2 == 0 else _LONG,
                tokenizer.cls_token_id,
                tokenizer.sep_token_id,
            )
        )
    return result


def calibrate(model_dir: Path, sequences: int) -> None:
    """Record the projection input maxima and store the scales under the model-config key."""
    import torch
    from transformers import BertTokenizer, SplinterModel

    from .model import resolve

    model_dir = Path(model_dir)
    cfg = resolve(model_dir)
    tensors = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    key = scale_key(
        cfg,
        {name.removeprefix("splinter."): value.float().numpy() for name, value in tensors.items()},
    )
    tokenizer = BertTokenizer.from_pretrained(model_dir, do_lower_case=False)
    model = SplinterModel.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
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
        for ids in calibration_ids(tokenizer, squad_rows(sequences)):
            model(input_ids=torch.tensor([ids], device="cuda"))

    expected = set(module_names(cfg["num_hidden_layers"]))
    if set(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(expected)}")
    table, excluded = split_outlier_scales(
        {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    )
    for name in excluded:
        print(f"leaving {name} unquantized: massive activation")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    order = {name: index for index, name in enumerate(module_names(cfg["num_hidden_layers"]))}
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
