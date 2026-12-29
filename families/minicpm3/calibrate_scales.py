# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation maxima of the MiniCPM3 decoder.

Not used when building an engine. Run it in the isolated reference environment of the family
tests (``tests/requirements.txt``) and commit the updated ``activation_amax.json``::

    python -m families.minicpm3.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``messages`` (rendered with the checkpoint's chat template; an empty turn
becomes "Continue.") or plain ``text``. The original checkpoint runs in PyTorch (float32) over
the first ``--max-tokens`` tokens of each sample, and forward pre-hooks record
``max(abs(input))`` of every decoder projection, the statistic of ModelOpt max calibration;
FP8 builds divide it by 448. A maximum above 20 times the median of its kind is stored as
``null`` (that projection stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_AMAX_FILENAME, PROJECTIONS, final_norm_head, scale_key

OUTLIER_RATIO = 20.0
_MODULE = re.compile(
    r"^model\.layers\.(\d+)\.(" + "|".join(re.escape(stem) for stem in PROJECTIONS) + r")$"
)


def drop_outliers(amax: dict[str, float]) -> dict[str, float | None]:
    """Replace a maximum above ``OUTLIER_RATIO`` x the median of its kind with None."""
    result: dict[str, float | None] = dict(amax)
    for stem in PROJECTIONS:
        kind = {name: value for name, value in amax.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def render(tokenizer, sample: dict) -> list[int]:
    if "text" in sample:
        return tokenizer.encode(sample["text"])
    turns = [
        {"role": message["role"], "content": message["content"] or "Continue."}
        for message in sample["messages"]
    ]
    return tokenizer.apply_chat_template(turns, tokenize=True)


def calibrate(model_dir: Path, samples: list[dict], max_tokens: int) -> dict:
    """Record the input maxima; return the activation-file entry of this checkpoint."""
    import torch
    from families.minicpm3.tests.reference import reference_model
    from transformers import AutoTokenizer

    model = reference_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=False, local_files_only=True
    )
    amax: dict[str, float] = {}

    def record(name):
        def hook(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].detach().abs().max()))

        return hook

    for name, module in model.named_modules():
        if _MODULE.match(name):
            module.register_forward_pre_hook(record(name))
    with torch.inference_mode():
        for sample in samples:
            model(torch.tensor([render(tokenizer, sample)[:max_tokens]], device="cuda"))
    config = model.config.to_dict()
    expected = {
        f"model.layers.{layer}.{stem}"
        for layer in range(config["num_hidden_layers"])
        for stem in PROJECTIONS
    }
    missing = sorted(expected - amax.keys())
    if missing:
        raise RuntimeError(f"calibration did not reach {missing[:4]}")
    return {
        "key": scale_key(config),
        "final_norm_head": final_norm_head(model.model.norm.weight.detach().float().cpu().numpy()),
        "input_amax": dict(sorted(drop_outliers(amax).items())),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_AMAX_FILENAME
    )
    args = parser.parse_args(argv)
    lines = args.prompts.read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in lines if line.strip()][: args.samples]
    entry = calibrate(args.model_dir, samples, args.max_tokens)
    table = json.loads(args.out.read_text()) if args.out.is_file() else {}
    table[entry.pop("key")] = entry
    args.out.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
