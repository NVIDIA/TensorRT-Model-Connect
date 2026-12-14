# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a LongT5 checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.longt5.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Hugging Face ``LongT5ForConditionalGeneration`` over the
calibration sources (encoder) and its own greedy outputs (decoder, 64 tokens) and records
``max(abs(input)) / 448`` of every quantized projection with forward pre-hooks (the
statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration sources (pinned dataset revision): 48 sources cut from the first articles of
the ``cnn_dailymail`` 3.0.0 train split, 16 each of up to 512, 2,048 and 4,096 tokens (the
largest profile). The text is disjoint from the WikiText-2 test paragraphs used to measure
the quality.

A projection whose scale is more than 20 times the median of the same projection in the
other layers has a massive activation: it is stored as ``null`` and stays bf16.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projections, scale_key

CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
CNN_FILE = "3.0.0/train-00000-of-00003.parquet"
SOURCES = ((16, 512), (16, 2048), (16, 4096))
SOURCE_ARTICLES = 600
TARGET_TOKENS = 64
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"((?:en|de)coder\.block\.\d+\.layer\.\d+\.\w+\.(?:q|k|v|o|wi_0|wi_1|wo))$"
)


def module_projection(module_name: str, names) -> str | None:
    """Scale-file name (the checkpoint module name) of a Hugging Face module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    return match.group(1) if match is not None and match.group(1) in names else None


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
    """Projection kind: the stack, the layer slot and the projection (``encoder.0.k``)."""
    stack, _, _, _, slot, _, projection = name.split(".")
    return f"{stack}.{slot}.{projection}"


def calibration_sources(tokenizer) -> list[list[int]]:
    """Token IDs of the calibration sources (each ends with the end-of-sequence token)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    articles = pq.read_table(path, columns=["article"]).column(0).to_pylist()[:SOURCE_ARTICLES]
    stream = tokenizer(" ".join(str(a) for a in articles), add_special_tokens=False).input_ids
    sources, start = [], 0
    for count, length in SOURCES:
        for _ in range(count):
            if start + length > len(stream):
                raise RuntimeError("not enough calibration text")
            sources.append(stream[start : start + length - 1] + [tokenizer.eos_token_id])
            start += length
    return sources


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoTokenizer, LongT5ForConditionalGeneration

    from .config import LongT5Config

    model_dir = Path(model_dir)
    config = LongT5Config.from_directory(model_dir)
    key = scale_key(config)
    names = set(projections(config))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sources = calibration_sources(tokenizer)
    model = LongT5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32)
    model = model.cuda().eval()
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    for module_name, module in model.named_modules():
        name = module_projection(module_name, names)
        if name is not None and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        for ids in sources:
            source = torch.tensor([ids], device="cuda")
            # Greedy decoding runs the decoder on its own outputs, one token at a time.
            model.generate(
                source, max_new_tokens=TARGET_TOKENS, do_sample=False, num_beams=1, min_length=0
            )
    expected = len(names)
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {expected}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in bf16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: entries[name] for name in projections(config)}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} bf16 entries for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
