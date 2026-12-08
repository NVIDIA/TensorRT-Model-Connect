# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a LUKE relation checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.luke.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Hugging Face ``LukeForEntityPairClassification`` model over the
calibration sentences and records ``max(abs(input)) / 448`` of every quantized projection with forward
pre-hooks (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration sentences (pinned dataset revision): 512 sentences of 40 to 300 characters from
the first articles of the ``cnn_dailymail`` 3.0.0 train split that have two capitalized
spans after the first word; the first span is the subject and the last the object, padded to
the 128-token profile as in a relation request. The text is disjoint from the WikiText-2 test
paragraphs used to measure the quality.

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
SENTENCES, MAX_TOKENS = 512, 128
_SPAN = re.compile(r"\b[A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*\b")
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


def entity_pair_sentences(texts, limit: int) -> list[tuple[str, list[tuple[int, int]]]]:
    """Sentences with two capitalized spans after the first word, as (text, [subject, object])."""
    result = []
    for text in texts:
        for sentence in re.split(r"(?<=[.!?]) ", text):
            if not 40 <= len(sentence) <= 300:
                continue
            spans = [(m.start(), m.end()) for m in _SPAN.finditer(sentence) if m.start() > 0]
            if len(spans) >= 2:
                result.append((sentence, [spans[0], spans[-1]]))
                if len(result) == limit:
                    return result
    raise RuntimeError("not enough calibration sentences")


def calibration_sentences() -> list[tuple[str, list[tuple[int, int]]]]:
    """The calibration sentences and their entity spans."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    articles = pq.read_table(path, columns=["article"]).column(0).to_pylist()
    return entity_pair_sentences((str(a) for a in articles), SENTENCES)


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import LukeForEntityPairClassification, LukeTokenizer

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    key = scale_key(config)
    tokenizer = LukeTokenizer.from_pretrained(model_dir, task="entity_pair_classification")
    model = LukeForEntityPairClassification.from_pretrained(model_dir, dtype=torch.float32)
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
        for text, spans in calibration_sentences():
            inputs = tokenizer(
                text,
                entity_spans=spans,
                padding="max_length",
                max_length=MAX_TOKENS,
                max_entity_length=2,
                return_tensors="pt",
            )
            model(**inputs.to("cuda"))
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
