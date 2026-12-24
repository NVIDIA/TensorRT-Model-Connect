# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of an ERNIE encoder checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.ernie.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Hugging Face ``ErnieModel`` over the calibration text and records
``max(abs(input)) / 448`` of every quantized projection with forward pre-hooks (the statistic
of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration text (pinned dataset revision): the first 1024 distinct sentences of the
``C-MTEB/LCQMC`` train split, one sentence per forward pass. The text is disjoint from the
LCQMC and STSB test pairs used to measure the quality.

A projection whose scale is more than 20 times the median of the same projection in the
other layers has a massive activation: it is stored as ``null`` and stays fp16.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    projection_name,
    scale_key,
)

LCQMC = ("C-MTEB/LCQMC", "17f9b096f80380fce5ed12a9be8be7784b337daf")
LCQMC_FILE = "data/train-00000-of-00001-83493a6b9e29a4d0.parquet"
SENTENCES = 1024
OUTLIER_RATIO = 20.0


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off the projections whose scale is above 20 times the median of their kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_kind(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > OUTLIER_RATIO * median[_kind(name)]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def _kind(name: str) -> str:
    """Projection kind of a scale-file name (``intermediate.dense`` or ``output.dense``)."""
    return name.split(".", 3)[3]


def calibration_sentences() -> list[str]:
    """The first 1024 distinct LCQMC train sentences, in file order."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(LCQMC[0], LCQMC_FILE, revision=LCQMC[1], repo_type="dataset")
    table = pq.read_table(path, columns=["sentence1", "sentence2"]).to_pylist()
    seen: dict[str, None] = {}
    for row in table:
        for sentence in (row["sentence1"], row["sentence2"]):
            if len(seen) < SENTENCES:
                seen.setdefault(sentence)
    if len(seen) < SENTENCES:
        raise RuntimeError("not enough calibration sentences")
    return list(seen)


def calibrate(model_dir: Path, max_length: int = 256) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoTokenizer, ErnieModel

    from .model import _read_config

    model_dir = Path(model_dir)
    cfg = _read_config(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = (
        ErnieModel.from_pretrained(model_dir, use_safetensors=True, dtype=torch.float32)
        .cuda()
        .eval()
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    wanted = {
        projection_name(layer, projection)
        for layer in range(cfg.num_hidden_layers)
        for projection in PROJECTIONS
    }
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    for module_name, module in model.named_modules():
        if module_name in wanted and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(module_name))
    with torch.inference_mode():
        for sentence in calibration_sentences():
            encoded = tokenizer(
                sentence, return_tensors="pt", truncation=True, max_length=max_length
            )
            model(**encoded.to("cuda"))
    if set(amax) != wanted or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(wanted)}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in fp16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    order = {
        projection_name(layer, projection): (layer, index)
        for layer in range(cfg.num_hidden_layers)
        for index, projection in enumerate(PROJECTIONS)
    }
    key = scale_key(cfg)
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(entries.items(), key=lambda item: order[item[0]]))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} fp16 entries for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
