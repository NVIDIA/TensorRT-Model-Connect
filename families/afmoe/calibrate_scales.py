# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the AFMoE feed-forward blocks.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.afmoe.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``messages`` (rendered with the checkpoint's chat
template) or plain ``text``. The original checkpoint runs in PyTorch (BF16) over
the first ``--max-tokens`` tokens of each sample, and forward pre-hooks record
``max(abs(input))`` of every gate (the gate and up projections share their
input) and down projection; the file stores that maximum divided by 448, the
statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration. A routed expert sees
only the tokens routed to it; the scale of a layer's routed experts is the
largest over its experts, since the engine runs them as one product.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX

# ``model.layers.N.mlp[.shared_experts|.experts.E].(gate_proj|down_proj)``
_MODULE = re.compile(
    r"(?:^|\.)(layers\.\d+\.mlp(?:\.shared_experts|\.experts)?)(?:\.\d+)?\.(gate_proj|down_proj)$"
)


def scale_name(module_name: str) -> str | None:
    """Scale-file name of a calibrated Transformers module name, else None."""
    match = _MODULE.search(module_name)
    if match is None:
        return None
    kind = "in" if match.group(2) == "gate_proj" else "down"
    return f"model.{match.group(1)}.{kind}"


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
) -> dict:
    """Record the input maxima; return the stored entry."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import load_config
    from .quantization import final_norm_head, scale_key, scale_names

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
            if args[0].numel():
                value = float(args[0].detach().abs().max())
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
    expected = scale_names(cfg)
    if sorted(maxima) != expected or not all(value > 0 for value in maxima.values()):
        raise RuntimeError(
            f"calibrated {len(maxima)} of {len(expected)} inputs, or one saw no data"
        )
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": {name: maxima[name] / FP8_E4M3_MAX for name in expected},
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(cfg)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--prompts", type=Path, required=True, help="JSONL with messages or text per line"
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    entry = calibrate(args.model_dir, samples, args.max_tokens, args.out)
    print(f"wrote {len(entry['scales'])} scales to {args.out}")


if __name__ == "__main__":
    main()
