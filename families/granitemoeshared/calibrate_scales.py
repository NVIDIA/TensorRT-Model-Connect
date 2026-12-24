# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the GraniteMoEShared decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.granitemoeshared.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``messages`` (rendered with the checkpoint's chat
template) or plain ``text``. The original checkpoint runs in PyTorch (BF16) over
the first ``--max-tokens`` tokens of each sample, and forward pre-hooks record
``max(abs(input))`` of the attention, packed routed-expert and shared-expert
projections; the file stores that maximum divided by 448, the statistic of
ModelOpt ``FP8_DEFAULT_CFG`` max calibration (ModelOpt does not wrap the packed
experts). An expert projection sees only the tokens routed to its experts, as
in the engine, whose other expert rows are discarded. A scale more than 20
times the median of its kind is stored as ``null``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS


OUTLIER_RATIO = 20.0
# Transformers module under ``model.layers.N.`` -> scale-file stem.
MODULES = {
    "self_attn.q_proj": "w_q",
    "self_attn.k_proj": "w_k",
    "self_attn.v_proj": "w_v",
    "self_attn.o_proj": "w_o",
    "block_sparse_moe.input_linear": "w_expert_in",
    "block_sparse_moe.output_linear": "w_expert_out",
    "shared_mlp.input_linear": "w_shared_in",
    "shared_mlp.output_linear": "w_shared_out",
}
_MODULE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(name) for name in MODULES) + r")$"
)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its kind with None."""
    result: dict[str, float | None] = dict(scales)
    for _, stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def scale_name(module_name: str) -> str | None:
    """``layer.N.<stem>`` of a calibrated module name, else None."""
    match = _MODULE.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{MODULES[match.group(2)]}"


def render(tokenizer, sample: dict) -> str:
    """Plain ``text``, or ``messages`` in the chat template (an empty turn becomes "Continue.")."""
    if "text" in sample:
        return sample["text"]
    turns = [
        {"role": message["role"], "content": message["content"] or "Continue."}
        for message in sample["messages"]
    ]
    return tokenizer.apply_chat_template(turns, tokenize=False)


def calibrate(
    model_dir: Path, samples: list[dict], max_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Record the input maxima; return the stored entry (outliers as None) and the raw scales."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import load_config
    from .quantization import final_norm_head, scale_key

    cfg = load_config(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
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
            for sample in samples:
                ids = tokenizer(
                    render(tokenizer, sample), add_special_tokens=False, return_tensors="pt"
                ).input_ids[:, :max_tokens]
                model(input_ids=ids.cuda())
    finally:
        for hook in hooks:
            hook.remove()
    expected = cfg.num_hidden_layers * len(PROJECTIONS)
    if len(maxima) != expected or not all(value > 0 for value in maxima.values()):
        raise RuntimeError(f"calibrated {len(maxima)} of {expected} inputs, or one saw no data")
    scales = {name: value / FP8_E4M3_MAX for name, value in maxima.items()}
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(cfg)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--prompts", type=Path, required=True, help="JSONL with messages or text per line"
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples, args.max_tokens, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
