# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the Bamba FP8 activation scales.

Users never run this. It loads the original checkpoint in Transformers (FP32),
wraps it with ModelOpt ``FP8_DEFAULT_CFG`` (max calibration), runs windows of
real text no longer than the build profile (64 tokens) and writes
``input_quantizer.amax / 448`` of every Mamba, attention and feed-forward
projection to ``fp8_activation_scales.json``.

    python -m families.bamba.calibrate_scales --model-dir <checkpoint> --prompts <file.jsonl>

Each line of the prompt file is a JSON object with ``text`` or with chat
``messages`` (``role`` and ``content``), for example Nemotron post-training
samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    ATTENTION_PROJECTIONS,
    FEED_FORWARD_PROJECTIONS,
    FP8_E4M3_MAX,
    MAMBA_PROJECTIONS,
    final_norm_head,
    projection_names,
    scale_key,
)

# A projection whose input range is this many times the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
STEMS = MAMBA_PROJECTIONS + ATTENTION_PROJECTIONS + FEED_FORWARD_PROJECTIONS


def scale_name(module_name: str) -> str | None:
    """``model.layers.3.mamba.in_proj`` -> ``layers.3.mamba.in_proj``; other modules -> None."""
    if not module_name.startswith("model.layers."):
        return None
    layer, _, stem = module_name.removeprefix("model.layers.").partition(".")
    if not layer.isdigit() or stem not in STEMS:
        return None
    return f"layers.{layer}.{stem}"


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` times the median of its kind with ``None``."""
    result: dict[str, float | None] = dict(scales)
    for stem in STEMS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def sample_text(record: dict) -> str:
    if "text" in record:
        return record["text"]
    return "\n".join(message["content"] for message in record["messages"])


def windows(token_lists: list[list[int]], length: int, count: int) -> list[list[int]]:
    """Up to ``count`` token windows of at most ``length`` tokens, a few per sample."""
    result = []
    for tokens in token_lists:
        for start in range(0, max(len(tokens) - 8, 1), length * 4):
            window = tokens[start:start + length]
            if window:
                result.append(window)
            if len(result) == count:
                return result
    return result


def calibrate(model_dir: Path, sequences: list[list[int]]) -> dict[str, float]:
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import BambaForCausalLM

    model = BambaForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).to("cuda").eval()

    def forward_loop(_):
        for ids in sequences:
            inputs = torch.tensor([ids], device="cuda")
            model.model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False)

    with torch.no_grad():
        mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        key = scale_name(name)
        if key is None:
            continue
        amax = module.input_quantizer.amax
        if amax is None:
            raise RuntimeError(f"ModelOpt recorded no input range for {key}")
        scales[key] = float(amax.float().max()) / FP8_E4M3_MAX
    return scales


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with text or messages")
    parser.add_argument("--count", type=int, default=512, help="number of token windows")
    parser.add_argument("--length", type=int, default=64, help="tokens per window")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME)
    args = parser.parse_args(argv)

    from safetensors import safe_open
    from transformers import AutoTokenizer

    from .model import resolve

    cfg = resolve(args.model_dir, args.length)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    records = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    sequences = windows([tokenizer.encode(sample_text(r)) for r in records], args.length, args.count)
    index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(args.model_dir / index["model.final_layernorm.weight"], framework="pt") as source:
        norm = source.get_tensor("model.final_layernorm.weight").float().numpy()
    scales = calibrate(args.model_dir, sequences)
    missing = sorted(set(projection_names(cfg)) - set(scales))
    if missing:
        raise RuntimeError(f"calibration missed {len(missing)} projections, first {missing[:4]}")
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[scale_key(cfg)] = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(mark_outliers(scales).items())),
    }
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales from {len(sequences)} windows to {args.output}")


if __name__ == "__main__":
    main()
