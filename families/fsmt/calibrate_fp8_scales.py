# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of an FSMT checkpoint.

Not used when building an engine. Run it once per model and commit the updated
``fp8_activation_scales.json``::

    python -m families.fsmt.calibrate_fp8_scales --model-dir <checkpoint>

It reads the first ``--sentences`` English sentences of newstest2018 (the WMT19 de-en
validation split of ``wmt/wmt19``, pinned revision) and translates each one with the
checkpoint in PyTorch (transformers, float32, the checkpoint's beam search), so the decoder
and the cross-attention see decode-time activations. A forward pre-hook records
``max(abs(input))`` of every quantized projection; the stored scale is that maximum / 448
(the ModelOpt ``max`` statistic). Needs network access, a GPU, ``transformers``,
``sacremoses`` and ``pyarrow``.

A projection whose input scale is more than 20 times the median of the same projection kind
has a massive activation and is stored as ``null``: the build leaves it fp16 on purpose.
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
    module_names,
    projection_name,
    scale_key,
)

_DATASET = "wmt/wmt19"
_DATASET_REVISION = "c8a87a86736e7bf10c74c22e9033eba9146774e9"
_SPLIT = "de-en/validation-00000-of-00001.parquet"
_OUTLIER_RATIO = 20.0
_KIND = re.compile(r"\.layers\.\d+\.")


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale above 20x the median of its projection kind by ``None``.

    The kind is the name without the layer index (``model.encoder.fc2``). Returns the table
    and the sorted names of the projections left fp16.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_KIND.sub(".", name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    for name, value in scales.items():
        table[name] = None if value > _OUTLIER_RATIO * median[_KIND.sub(".", name)] else value
    return table, sorted(name for name, value in table.items() if value is None)


def calibration_sentences(count: int) -> list[str]:
    """The first ``count`` English sentences of newstest2018."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(_DATASET, _SPLIT, repo_type="dataset", revision=_DATASET_REVISION)
    rows = pq.read_table(path, columns=["translation"]).slice(0, count).to_pylist()
    return [row["translation"]["en"] for row in rows]


def calibrate(model_dir: Path, count: int) -> None:
    """Record the projection input maxima and store the scales under the model-config key."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from .config import Config
    from .weights import load_weights

    model_dir = Path(model_dir)
    config = Config.from_directory(model_dir, None)
    key = scale_key(config, load_weights(model_dir, config))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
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
        for sentence in calibration_sentences(count):
            source = tokenizer(sentence, return_tensors="pt").to("cuda")
            model.generate(**source, max_new_tokens=128)

    names = module_names(config)
    if set(amax) != set(names) or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(names)}")
    table, excluded = split_outlier_scales(
        {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    )
    for name in excluded:
        print(f"leaving {name} fp16: massive activation")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = {name: table[name] for name in names}
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table) - len(excluded)} scales ({len(excluded)} null) for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sentences", type=int, default=256)
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.sentences)


if __name__ == "__main__":
    main()
