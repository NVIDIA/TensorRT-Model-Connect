# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the FlexOlmo decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.flex_olmo.calibrate_scales --model-dir <checkpoint> --texts <jsonl>

Each JSONL line holds plain ``text``. The original checkpoint runs in PyTorch
(FP32, eager attention and experts) over the first ``--max-tokens`` tokens of
each sample, and the largest absolute input of every quantized projection is
recorded (max calibration, the statistic of ModelOpt ``FP8_DEFAULT_CFG``). The
expert forward is replaced by an equivalent one that also records the input of
each expert's down projection, because the experts are stored as stacked
tensors that ModelOpt does not wrap. The file stores ``amax / 448``; a scale
more than 20 times the median of its kind is stored as ``null`` (that
projection stays BF16).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    final_norm_head,
    scale_key,
    scale_names,
)

OUTLIER_RATIO = 20.0


def kind(name: str) -> str:
    """Projection kind of a scale name: ``attn_in``, ``o_proj``, ``experts_in`` or ``down_proj``."""
    return name.rsplit(".", 1)[-1]


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its kind with None."""
    result: dict[str, float | None] = dict(scales)
    for group in {kind(name) for name in scales}:
        values = [value for name, value in scales.items() if kind(name) == group]
        median = statistics.median(values)
        for name, value in scales.items():
            if kind(name) == group and value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def scales_from_amax(config, amax: dict[str, float]) -> dict[str, float | None]:
    """``amax / 448`` for every recipe input, refusing a missing or zero amax."""
    scales = {}
    for name in scale_names(config):
        value = amax.get(name)
        if value is None or not value > 0:
            raise ValueError(f"calibration saw no input for {name}")
        scales[name] = value / FP8_E4M3_MAX
    return drop_outliers(scales)


def record_amax(model, samples) -> dict[str, float]:
    """Run ``samples`` (token id lists) through ``model`` and return the amax of every recipe input."""
    import torch

    amax: dict[str, float] = {}

    def put(name, tensor):
        amax[name] = max(amax.get(name, 0.0), float(tensor.detach().abs().max()))

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        # Same math as the eager FlexOlmoExperts forward, plus the recorded inputs.
        final = torch.zeros_like(hidden_states)
        put(f"layer.{self.calibration_layer}.experts_in", hidden_states)
        for expert in range(self.num_experts):
            token_idx, k_pos = (top_k_index == expert).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            gate, up = torch.nn.functional.linear(
                hidden_states[token_idx], self.gate_up_proj[expert]
            ).chunk(2, dim=-1)
            inner = self.act_fn(gate) * up
            put(f"layer.{self.calibration_layer}.expert.{expert}.down_proj", inner)
            output = (
                torch.nn.functional.linear(inner, self.down_proj[expert])
                * top_k_weights[token_idx, k_pos, None]
            )
            final.index_add_(0, token_idx, output.to(final.dtype))
        return final

    hooks = []
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        hooks.append(
            attention.q_proj.register_forward_pre_hook(
                lambda module, args, name=f"layer.{index}.attn_in": put(name, args[0])
            )
        )
        hooks.append(
            attention.o_proj.register_forward_pre_hook(
                lambda module, args, name=f"layer.{index}.o_proj": put(name, args[0])
            )
        )
        experts = layer.mlp.experts
        experts.calibration_layer = index
        experts.forward = experts_forward.__get__(experts)
    try:
        with torch.inference_mode():
            for ids in samples:
                model(torch.tensor([ids], device=model.device))
    finally:
        for hook in hooks:
            hook.remove()
    return amax


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--texts", type=Path, required=True, help="JSONL with one {'text': ...} per line"
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--min-tokens", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoTokenizer, FlexOlmoForCausalLM

    from .checkpoint import Config, Weights, read_object

    torch.backends.cuda.matmul.allow_tf32 = False
    config = Config.from_metadata(read_object(args.model_dir / "config.json"))
    with Weights(args.model_dir, config) as weights:
        identity = final_norm_head(weights["model.norm.weight"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    samples = []
    for line in args.texts.read_text(encoding="utf-8").splitlines():
        ids = tokenizer(json.loads(line)["text"], add_special_tokens=False).input_ids[
            : args.max_tokens
        ]
        if len(ids) >= args.min_tokens:
            samples.append(ids)
    model = (
        FlexOlmoForCausalLM.from_pretrained(
            args.model_dir,
            dtype=torch.float32,
            attn_implementation="eager",
            experts_implementation="eager",
        )
        .cuda()
        .eval()
    )
    scales = scales_from_amax(config, record_amax(model, samples))
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    table[scale_key(config)] = {
        "final_norm_head": identity,
        "calibration": {
            "samples": len(samples),
            "tokens": sum(map(len, samples)),
            "max_tokens": args.max_tokens,
        },
        "scales": scales,
    }
    args.output.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    dropped = sorted(name for name, value in scales.items() if value is None)
    print(
        f"wrote {len(scales)} scales for {scale_key(config)} to {args.output}; BF16 outliers: {dropped}"
    )


if __name__ == "__main__":
    main()
