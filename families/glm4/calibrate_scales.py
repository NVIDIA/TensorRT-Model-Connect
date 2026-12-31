# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of the GLM4 decoder projections.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.glm4.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

Each line of the samples file is ``{"messages": [{"role": ..., "content": ...}, ...]}``
(a chat with the assistant answer) or ``{"text": ...}``. Chats are formatted with the
checkpoint's chat template; every sample is truncated to ``--tokens`` tokens. The original
checkpoint runs in PyTorch (BF16) and a forward pre-hook on every decoder projection records
the largest absolute input (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).
The file stores ``amax / 448`` of every projection; a scale more than 20 times the median of
its projection kind is stored as ``null`` (that projection stays BF16).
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
    STEMS,
    final_norm_head,
)

OUTLIER_RATIO = 20.0
_PROJECTION = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(hf) for hf, _ in PROJECTIONS) + r")$"
)


def projection_name(module_name: str) -> str | None:
    """``layer.N.<stem>`` of a decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for _, stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def sample_text(tokenizer, sample: dict) -> str:
    """The text of one calibration sample (a chat in the checkpoint template, or raw text)."""
    if "messages" in sample:
        return tokenizer.apply_chat_template(sample["messages"], tokenize=False)
    return sample["text"]


def calibrate(model_dir: Path, samples: list[dict], tokens: int) -> tuple[dict, dict]:
    """Record the projection input ranges over ``samples``.

    Returns the stored entry (outliers as None) and the raw scales.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import load_config
    from .quantization import scale_key

    config = load_config(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True
    )
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    amax: dict[str, float] = {}
    hooks = []
    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is None:
            continue

        def record(_, inputs, name=name):
            value = float(inputs[0].detach().abs().amax().float())
            amax[name] = max(amax.get(name, 0.0), value)

        hooks.append(module.register_forward_pre_hook(record))
    expected = config.num_hidden_layers * len(PROJECTIONS)
    if len(hooks) != expected:
        raise RuntimeError(f"found {len(hooks)} GLM4 projections, expected {expected}")
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            ids = tokenizer(sample_text(tokenizer, sample), return_tensors="pt").input_ids
            model(input_ids=ids[:, :tokens].to(model.device), use_cache=False)
            if (index + 1) % 16 == 0:
                print(f"calibrated {index + 1}/{len(samples)} samples", flush=True)
    for hook in hooks:
        hook.remove()
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError("a GLM4 projection saw no calibration data")
    raw = {name: amax[name] / FP8_E4M3_MAX for name in sorted(amax)}
    entry = {
        "final_norm_head": final_norm_head(model.model.norm.weight.detach().float().cpu()),
        "samples": len(samples),
        "tokens": tokens,
        "scales": drop_outliers(raw),
    }
    return {scale_key(config): entry}, raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True, help="JSONL calibration samples")
    parser.add_argument("--count", type=int, default=160, help="samples to use")
    parser.add_argument("--tokens", type=int, default=1024, help="tokens per sample")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    parser.add_argument("--raw", type=Path, help="also write the scales before outlier removal")
    args = parser.parse_args(argv)
    lines = args.samples.read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in lines if line.strip()][: args.count]
    entries, raw = calibrate(args.model_dir, samples, args.tokens)
    table = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    table.update(entries)
    args.out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if args.raw is not None:
        args.raw.write_text(json.dumps(raw, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    dropped = [
        name for entry in entries.values() for name, v in entry["scales"].items() if v is None
    ]
    print(f"wrote {len(raw)} scales to {args.out}; unquantized outliers: {dropped}")


if __name__ == "__main__":
    main()
