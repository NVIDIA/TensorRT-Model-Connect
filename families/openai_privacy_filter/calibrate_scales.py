# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 input scales of the privacy-filter experts.

Not used when building an engine. Calibrate each supported checkpoint and commit
the updated ``fp8_activation_scales.json``::

    python -m families.openai_privacy_filter.calibrate_scales --model-dir <checkpoint> \\
        --texts <jsonl>

Each JSONL line holds one ``text``. The texts are joined (separated by a blank
line) into documents of ``--max-tokens`` tokens, and the original checkpoint runs
in PyTorch (float32) over each document. A forward pre-hook records
``max(abs(input))`` of each layer's experts; the file stores that maximum divided
by 448, the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration (ModelOpt
does not wrap the packed experts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, STEMS

# Transformers module under ``model.layers.N.`` -> scale-file stem.
MODULES = {"mlp.experts": "expert_gate_up"}
_MODULE = re.compile(r"(?:^|\.)layers\.(\d+)\.(" + "|".join(map(re.escape, MODULES)) + r")$")


def scale_name(module_name: str) -> str | None:
    """``layer.N.<stem>`` of a calibrated module name, else None."""
    match = _MODULE.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{MODULES[match.group(2)]}"


def documents(tokenizer, texts: list[str], max_tokens: int) -> list[list[int]]:
    """Token ids of the texts joined by blank lines, cut into documents of ``max_tokens``."""
    result, current = [], []
    for text in texts:
        current += tokenizer("\n\n" + text)["input_ids"]
        while len(current) >= max_tokens:
            result.append(current[:max_tokens])
            current = current[max_tokens:]
    if current:
        result.append(current)
    return result


def calibrate(model_dir: Path, texts: list[str], max_tokens: int, out: Path | None = None) -> dict:
    """Record the input maxima; return the stored entry and update ``out`` when given."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from .config import ModelConfig
    from .quantization import final_norm_head, scale_key

    config = ModelConfig.from_dir(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, dtype=torch.float32)
    model = model.cuda().eval()
    maxima: dict[str, float] = {}
    hooks = []
    for name, module in model.named_modules():
        key = scale_name(name)
        if key is None:
            continue

        def record(module, args, key=key):
            value = float(args[0].detach().abs().max()) if args[0].numel() else 0.0
            maxima[key] = max(maxima.get(key, 0.0), value)

        hooks.append(module.register_forward_pre_hook(record))
    try:
        with torch.no_grad():
            for ids in documents(tokenizer, texts, max_tokens):
                model(input_ids=torch.tensor([ids], device="cuda"))
    finally:
        for hook in hooks:
            hook.remove()
    expected = config.num_hidden_layers * len(STEMS)
    if len(maxima) != expected or not all(value > 0 for value in maxima.values()):
        raise RuntimeError(f"calibrated {len(maxima)} of {expected} inputs, or one saw no data")
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": {name: maxima[name] / FP8_E4M3_MAX for name in sorted(maxima)},
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(config)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True, help="JSONL with one text per line")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    lines = args.texts.read_text(encoding="utf-8").splitlines()
    texts = [json.loads(line)["text"] for line in lines if line.strip()]
    entry = calibrate(args.model_dir, texts, args.max_tokens, args.out)
    print(f"wrote {len(entry['scales'])} scales to {args.out}")


if __name__ == "__main__":
    main()
