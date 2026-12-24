# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer step: calibrate the FP8 expert input scales of an OLMoE checkpoint.

Runs the BF16 checkpoint in PyTorch over real text (one text per line of ``--texts``, at most
``--max-tokens`` tokens each; the committed scales used the first 512 ``cnn_dailymail`` 3.0.0
train articles at 512 tokens) and records, per layer, the largest absolute input of any routed
expert for the gate/up and the down projection (the ModelOpt ``FP8_DEFAULT_CFG`` max statistic,
taken over the tokens routed to each expert). Every expert must receive tokens. The scale
``amax / 448`` is merged into ``fp8_activation_scales.json`` under the model config key with the
final-norm fingerprint. Users never run this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from families.olmoe.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    final_norm_head,
    scale_key,
    scale_name,
)


def expert_scales(amax: dict[str, float], counts: dict[int, list[int]], layers: int) -> dict[str, float]:
    """``amax / 448`` per layer and projection; raise when an expert saw no token or an amax is missing."""
    scales = {}
    for layer in range(layers):
        if layer not in counts or min(counts[layer]) == 0:
            raise ValueError(f"olmoe calibration left an expert of layer {layer} without tokens")
        for projection in PROJECTIONS:
            name = scale_name(layer, projection)
            if not amax.get(name, 0) > 0:
                raise ValueError(f"olmoe calibration has no input amax for {name}")
            scales[name] = amax[name] / FP8_E4M3_MAX
    return scales


def calibrate(model_dir: Path, texts: list[str], max_tokens: int):
    """Run the BF16 model; return ``(amax per scale name, tokens per expert per layer, config, norm)``."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    amax, counts = {}, {}

    def note(name, value):
        amax[name] = max(amax.get(name, 0.0), float(value))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        layer = self.olmoe_layer
        count = counts.setdefault(layer, [0] * self.num_experts)
        final = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            slot, token = torch.where((top_k_index == expert).T)
            if token.numel() == 0:
                continue
            count[expert] += token.numel()
            current = hidden_states[token]
            note(scale_name(layer, "gate_up"), current.abs().amax())
            gate, up = F.linear(current, self.gate_up_proj[expert]).chunk(2, dim=-1)
            hidden = self.act_fn(gate) * up
            note(scale_name(layer, "down"), hidden.abs().amax())
            hidden = F.linear(hidden, self.down_proj[expert]) * top_k_weights[token, slot, None]
            final.index_add_(0, token, hidden.to(final.dtype))
        return final

    for index, layer in enumerate(model.model.layers):
        experts = layer.mlp.experts
        experts.olmoe_layer = index
        experts.forward = forward.__get__(experts)
    with torch.inference_mode():
        for text in texts:
            ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens].cuda()
            model(ids)
    config = model.config.to_dict()
    norm = model.model.norm.weight.float().cpu().numpy()
    return amax, counts, config, norm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True, help="UTF-8 file, one text per line")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME)
    args = parser.parse_args(argv)
    texts = [line for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
    amax, counts, config, norm = calibrate(args.model_dir, texts, args.max_tokens)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    table[scale_key(config)] = {
        "final_norm_head": final_norm_head(norm),
        "scales": expert_scales(amax, counts, config["num_hidden_layers"]),
    }
    args.output.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table[scale_key(config)]['scales'])} scales for {scale_key(config)} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
