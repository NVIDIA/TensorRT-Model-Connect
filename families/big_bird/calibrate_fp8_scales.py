# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a BigBird checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.big_bird.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Hugging Face ``BigBirdForPreTraining`` model over the calibration
text and records ``max(abs(input)) / 448`` of every quantized projection with forward
pre-hooks (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration text (pinned dataset revision): the first 160 articles of the ``cnn_dailymail``
3.0.0 train split, 512 tokens each, and 8 sequences of 4096 tokens cut from the next 200
articles (the block-sparse attention path), with 15% of the tokens replaced by ``[MASK]``
as in a masked-token request. The text is disjoint from the WikiText-2 test paragraphs used
to measure the quality.

A projection whose scale is more than 20 times the median of the same projection in the
other layers has a massive activation: it is stored as ``null`` and stays fp16.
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
    PROJECTIONS,
    projection_name,
    scale_key,
)

CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
CNN_FILE = "3.0.0/train-00000-of-00003.parquet"
ARTICLES, MAX_TOKENS = 160, 512
LONG = (8, 4096)
LONG_SOURCE_ARTICLES = 200
MASK_RATE = 0.15
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)layer\.(\d+)\.(" + "|".join(re.escape(p) for p in PROJECTIONS) + r")$"
)


def module_projection(module_name: str) -> str | None:
    """Scale-file name (``layer.N.<projection>``) of a Hugging Face module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    return None if match is None else projection_name(int(match.group(1)), match.group(2))


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off the projections whose scale is above 20 times the median of their kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(name.split(".", 2)[2], []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > OUTLIER_RATIO * median[name.split(".", 2)[2]]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def calibration_token_ids(tokenizer) -> list[list[int]]:
    """Token IDs of the calibration sequences, with ``[MASK]`` at 15% of the positions."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    articles = [str(a) for a in pq.read_table(path, columns=["article"]).column(0).to_pylist()]
    body = MAX_TOKENS - 2
    sequences = [
        tokenizer(article, add_special_tokens=False).input_ids[:body]
        for article in articles[:ARTICLES]
    ]
    source = articles[ARTICLES : ARTICLES + LONG_SOURCE_ARTICLES]
    stream = tokenizer(" ".join(source), add_special_tokens=False).input_ids
    count, length = LONG
    if count * (length - 2) > len(stream):
        raise RuntimeError("not enough text for the long calibration sequences")
    sequences += [stream[i * (length - 2) : (i + 1) * (length - 2)] for i in range(count)]
    rng = np.random.default_rng(0)
    result = []
    for ids in sequences:
        ids = [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
        for index in rng.choice(np.arange(1, len(ids) - 1), int(MASK_RATE * len(ids)), False):
            ids[index] = tokenizer.mask_token_id
        result.append(ids)
    return result


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoTokenizer, BigBirdForPreTraining

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    key = scale_key(config)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sequences = calibration_token_ids(tokenizer)
    model = BigBirdForPreTraining.from_pretrained(model_dir, attn_implementation="eager")
    model = model.cuda().eval()
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    for module_name, module in model.named_modules():
        name = module_projection(module_name)
        if name is not None and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        for ids in sequences:
            # Transformers switches to full attention for a short input and keeps that
            # setting; restore the block-sparse path that long inputs use in the engine.
            model.bert.set_attention_type("block_sparse")
            model(input_ids=torch.tensor([ids], device="cuda"))
    expected = config["num_hidden_layers"] * len(PROJECTIONS)
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {expected}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in fp16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(entries.items(), key=_order))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} fp16 entries for {key!r} to {path}")


def _order(item: tuple[str, object]) -> tuple[int, int]:
    _, layer, projection = item[0].split(".", 2)
    return int(layer), PROJECTIONS.index(projection)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
