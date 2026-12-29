# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Laguna feed-forward blocks.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.laguna.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``messages`` (rendered with the checkpoint's chat
template) or plain ``text``. The original checkpoint runs in PyTorch (BF16) over
the first ``--max-tokens`` tokens of each sample and records ``max(abs(input))``
of every quantized input; the file stores that maximum divided by 448, the
statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration:

* ``model.layers.<i>.mlp.in``: the rows entering the layer's feed-forward block
  (gate and up projections of the dense MLP, shared expert and routed experts),
  read at the dense MLP's or the shared expert's gate projection;
* ``model.layers.<i>.mlp.down`` / ``mlp.shared_experts.down``: the down
  projection inputs of the dense MLP and the shared expert;
* ``model.layers.<i>.mlp.experts.down``: ``silu(gate) * up`` of every routed
  expert over the tokens routed to it, the largest over the layer's experts,
  since the engine runs them as one product. Transformers keeps the experts as
  fused 3-D parameters, so this one is recomputed from the experts' inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX

# ``model.layers.N.mlp[.shared_experts].(gate_proj|down_proj)`` and ``model.layers.N.mlp.experts``
_MODULE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp(?:(\.shared_experts)?\.(gate_proj|down_proj)|(\.experts))$"
)


def scale_name(module_name: str) -> str | None:
    """Scale-file name of a calibrated Transformers module name, else None."""
    match = _MODULE.search(module_name)
    if match is None:
        return None
    layer, shared, projection, experts = match.groups()
    prefix = f"model.layers.{layer}.mlp"
    if experts:
        return f"{prefix}.experts.down"
    if projection == "gate_proj":
        return f"{prefix}.in"
    return f"{prefix}{shared or ''}.down"


def render(tokenizer, sample: dict) -> str:
    """Plain ``text``, or ``messages`` in the chat template (an empty turn becomes "Continue.")."""
    if "text" in sample:
        return sample["text"]
    turns = [
        {"role": message["role"], "content": message["content"] or "Continue."}
        for message in sample["messages"]
    ]
    return tokenizer.apply_chat_template(turns, tokenize=False)


def routed_expert_maximum(module, hidden_states, top_k_index) -> float:
    """Largest ``|silu(gate) * up|`` of the routed experts over the tokens routed to each."""
    import torch

    largest = 0.0
    for expert in torch.unique(top_k_index).tolist():
        rows = hidden_states[(top_k_index == expert).any(-1)]
        gate, up = torch.nn.functional.linear(rows, module.gate_up_proj[expert]).chunk(2, dim=-1)
        largest = max(largest, float((module.act_fn(gate) * up).abs().max()))
    return largest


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
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda", experts_implementation="eager"
    ).eval()
    maxima: dict[str, float] = {}
    hooks = []

    def keep(key: str, value: float) -> None:
        maxima[key] = max(maxima.get(key, 0.0), value)

    for name, module in model.named_modules():
        key = scale_name(name)
        if key is None:
            continue
        if key.endswith(".experts.down"):

            def record_experts(module, args, kwargs, key=key):
                values = list(args) + [
                    kwargs[n] for n in ("hidden_states", "top_k_index") if n in kwargs
                ]
                if values[0].numel():
                    keep(key, routed_expert_maximum(module, values[0], values[1]))

            hooks.append(module.register_forward_pre_hook(record_experts, with_kwargs=True))
            continue

        def record(module, args, key=key):
            if args[0].numel():
                keep(key, float(args[0].detach().abs().max()))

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
