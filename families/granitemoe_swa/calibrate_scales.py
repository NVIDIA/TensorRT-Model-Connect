# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Granite SWA MoE backbone.

Not used when building an engine. Calibrate each supported checkpoint and commit
the updated ``fp8_activation_scales.json``::

    python -m families.granitemoe_swa.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds plain ``text``. The original checkpoint runs in PyTorch
(BF16) over the first ``--max-tokens`` tokens of each sample, and forward
pre-hooks on the packed experts record ``max(abs(input))`` of every product in the
recipe; the file stores that maximum divided by 448, the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max
calibration (ModelOpt does not wrap the packed experts). The expert down input is
taken over the tokens routed to each expert, as in the engine, whose other expert
rows are discarded. A scale more than 20 times the median of its kind is stored as
``null``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS


OUTLIER_RATIO = 20.0
_EXPERTS = re.compile(r"(?:^|\.)(layers\.\d+\.block_sparse_moe)\.experts$")


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its kind with None."""
    result: dict[str, float | None] = dict(scales)
    for projection in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + projection)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def experts_name(module_name: str) -> str | None:
    """``layers.N.block_sparse_moe`` of a packed experts module name, else None."""
    match = _EXPERTS.search(module_name)
    return None if match is None else match.group(1)


def routed_down_inputs(module, hidden, top_k_index):
    """``max(abs(input))`` of the expert down products over the tokens routed to each expert."""
    import torch

    largest = 0.0
    inner = module.intermediate_dim
    for expert in torch.unique(top_k_index).tolist():
        tokens = (top_k_index == expert).any(dim=-1)
        gate_up = hidden[tokens] @ module.gate_up_proj[expert].T
        value = module.act_fn(gate_up[:, :inner]) * gate_up[:, inner:]
        largest = max(largest, float(value.abs().max()))
    return largest


def calibrate(
    model_dir: Path, samples: list[str], max_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Record the input maxima; return the stored entry (outliers as None) and the raw scales."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .model import resolve
    from .quantization import final_norm_head, scale_key

    cfg = resolve(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    maxima: dict[str, float] = {}
    hooks = []
    for name, module in model.named_modules():
        stem = experts_name(name)
        if stem is not None:

            def record_experts(module, args, stem=stem):
                hidden, top_k_index = args[0].detach(), args[1]
                for key, value in (
                    (stem + ".experts.gate_up_proj", float(hidden.abs().max())),
                    (stem + ".experts.down_proj", routed_down_inputs(module, hidden, top_k_index)),
                ):
                    maxima[key] = max(maxima.get(key, 0.0), value)

            hooks.append(module.register_forward_pre_hook(record_experts))
    try:
        with torch.no_grad():
            for text in samples:
                ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens]
                model(input_ids=ids.cuda(), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    expected = cfg["num_hidden_layers"] * len(PROJECTIONS)
    if len(maxima) != expected or not all(value > 0 for value in maxima.values()):
        raise RuntimeError(f"calibrated {len(maxima)} of {expected} inputs, or one saw no data")
    scales = {name: value / FP8_E4M3_MAX for name, value in maxima.items()}
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items(), key=lambda item: _order(item[0]))),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(cfg)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def _order(name: str) -> tuple[int, int]:
    _, layer, projection = name.split(".", 2)
    return int(layer), PROJECTIONS.index(projection)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with text per line")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line)["text"] for line in args.prompts.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples, args.max_tokens, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
