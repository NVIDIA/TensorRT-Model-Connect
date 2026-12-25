# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer step: calibrate the FP8 routed-expert input scales of a LLaDA2 checkpoint.

Runs the BF16 checkpoint in PyTorch (the reviewed upstream modules of the checkpoint) over real
text (``--texts``: JSON lines with a ``text`` field) the way block diffusion decoding sees it:
each text is cut to at most ``--max-tokens`` tokens (a multiple of the 8-token block), the
block-causal attention mask is applied, and each position of the last block is replaced by the
mask token with probability 0.5. Per MoE layer it records the largest absolute input of any
routed expert for the gate/up and for the down projection (the ModelOpt ``FP8_DEFAULT_CFG`` max
statistic, over the tokens routed to each expert). At most ``MAX_IDLE_EXPERTS`` experts of a
layer may receive no token. The scale ``amax / 448`` is merged into ``fp8_activation_scales.json``
under the model config key with the final-norm fingerprint. Users never run this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from families.llada2_moe.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    INPUTS,
    final_norm_head,
    moe_layers,
    scale_key,
    scale_name,
)

BLOCK = 8
MASK_ID = 156895
# Experts of a layer that may receive no calibration token: the scales are shared by all experts
# of a layer, and the committed calibration left at most 21 of 256 idle (layer 19).
MAX_IDLE_EXPERTS = 32


def expert_scales(amax: dict[str, float], counts: dict[int, list[int]], config) -> dict[str, float]:
    """``amax / 448`` per MoE layer and input.

    The scales are shared by all experts of a layer. Raise when too many experts of a layer saw
    no token (more than ``MAX_IDLE_EXPERTS``) or an amax is missing.
    """
    scales = {}
    for layer in moe_layers(config):
        idle = sum(count == 0 for count in counts.get(layer, [0]))
        if layer not in counts or idle > MAX_IDLE_EXPERTS:
            raise ValueError(
                f"llada2_moe calibration left {idle} experts of layer {layer} without tokens"
            )
        for kind in INPUTS:
            name = scale_name(layer, kind)
            if not amax.get(name, 0) > 0:
                raise ValueError(f"llada2_moe calibration has no input amax for {name}")
            scales[name] = amax[name] / FP8_E4M3_MAX
    return scales


def windows(token_lists: list[list[int]], max_tokens: int, seed: int = 0) -> list[list[int]]:
    """Whole 8-token blocks of each list; last-block positions masked with probability 0.5."""
    import numpy as np

    generator = np.random.default_rng(seed)
    result = []
    for ids in token_lists:
        length = min(len(ids), max_tokens) // BLOCK * BLOCK
        if length < 2 * BLOCK:
            continue
        window = list(ids[:length])
        for position in range(length - BLOCK, length):
            if generator.random() < 0.5:
                window[position] = MASK_ID
        result.append(window)
    return result


def calibrate(model_dir: Path, texts: list[str], max_tokens: int):
    """Run the BF16 model; return ``(amax per scale name, tokens per expert, config, norm)``."""
    import torch
    from transformers import AutoTokenizer

    from families.llada2_moe.tests.reference import upstream

    source = upstream(model_dir)
    config = source.LLaDA2MoeConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    config._attn_implementation = "eager"
    model = source.LLaDA2MoeModelLM.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16, local_files_only=True
    )
    model = model.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=False, local_files_only=True
    )
    amax, counts = {}, {}

    def note(name, value):
        amax[name] = max(amax.get(name, 0.0), float(value))

    for layer in moe_layers(config.to_dict()):
        experts = model.model.layers[layer].mlp.experts
        counts[layer] = [0] * len(experts)
        for index, expert in enumerate(experts):

            def gate_up(module, args, layer=layer, index=index):
                counts[layer][index] += args[0].shape[0]
                note(scale_name(layer, "gate_up"), args[0].abs().amax())

            def down(module, args, layer=layer):
                note(scale_name(layer, "down"), args[0].abs().amax())

            expert.gate_proj.register_forward_pre_hook(gate_up)
            expert.down_proj.register_forward_pre_hook(down)
    token_lists = [tokenizer(text).input_ids for text in texts]
    with torch.inference_mode():
        for window in windows(token_lists, max_tokens):
            length = len(window)
            blocks = torch.tril(torch.ones(length // BLOCK, length // BLOCK, device="cuda"))
            mask = blocks.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
            model(
                torch.tensor([window], device="cuda"),
                attention_mask=mask[None, None].to(torch.bfloat16),
                position_ids=torch.arange(length, device="cuda")[None],
            )
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    return amax, counts, config.to_dict(), norm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True, help="JSON lines with a text field")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    texts = [
        json.loads(line)["text"]
        for line in args.texts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    amax, counts, config, norm = calibrate(args.model_dir, texts, args.max_tokens)
    for layer, count in sorted(counts.items()):
        print(
            f"layer {layer}: {sum(c == 0 for c in count)} idle experts, min {min(count)} tokens, "
            f"gate_up amax {amax.get(scale_name(layer, 'gate_up'))}, "
            f"down amax {amax.get(scale_name(layer, 'down'))}"
        )
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    table[scale_key(config)] = {
        "final_norm_head": final_norm_head(norm),
        "scales": expert_scales(amax, counts, config),
    }
    args.output.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {len(table[scale_key(config)]['scales'])} scales for {scale_key(config)} "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
