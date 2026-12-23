# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the FP8 expert activation scales of a Ling 3.0 hybrid checkpoint.

Not used when building an engine. Calibrate each supported checkpoint once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.bailing_hybrid.calibrate_fp8_scales fetch \
        --model-dir <original BF16 checkpoint> --out prompts.jsonl
    python -m families.bailing_hybrid.calibrate_fp8_scales calibrate \
        --model-dir <original BF16 checkpoint> --prompts prompts.jsonl

``fetch`` writes 512 cnn_dailymail training articles with their highlights in the model's
chat template (448 of up to 512 tokens, 64 of up to 1024). ``calibrate`` runs the BF16 model
in PyTorch (the checkpoint's own modeling code, in the reference environment of
``tests/requirements.txt``) and records the largest absolute input of the routed experts of
every MoE layer over the tokens routed to them (the ModelOpt ``max`` statistic): the gate/up
input and the down input, each shared by all experts of the layer. It stores ``amax / 448``
and ``null`` for an input above ``OUTLIER_RATIO`` x the median of its kind (it stays fp32).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    final_norm_head,
    outlier_scales,
    quantized_names,
    scale_key,
)

_DATASET = "abisee/cnn_dailymail"
_TRAIN_SHARD = "3.0.0/train-00000-of-00003.parquet"
_SAMPLES = 512
_EXPERT = re.compile(r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj$")


def chat_text(tokenizer, article: str, highlights: str) -> str:
    """One calibration sample: a summarization request and its reference answer."""
    messages = [
        {"role": "user", "content": "Summarize the following news article.\n\n" + article},
        {"role": "assistant", "content": highlights},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def token_limit(index: int) -> int:
    """Every eighth sample is a long one, so the static scales cover longer contexts."""
    return 1024 if index % 8 == 7 else 512


def scale_name(module: str) -> tuple[str, int] | None:
    """Scale-file name and expert index of a routed-expert Linear, None for other modules."""
    match = _EXPERT.match(module)
    if match is None:
        return None
    stem = "gate_up" if match.group(3) in ("gate", "up") else "down"
    return f"{match.group(1)}.{stem}", int(match.group(2))


def fetch_prompts(model_dir: Path, out: Path) -> None:
    """Write the calibration samples as JSONL."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    path = hf_hub_download(_DATASET, _TRAIN_SHARD, repo_type="dataset")
    rows = []
    for row in pq.read_table(path).to_pylist():
        if len(rows) == _SAMPLES:
            break
        overhead = len(
            tokenizer(
                chat_text(tokenizer, "", row["highlights"]), add_special_tokens=False
            ).input_ids
        )
        article = tokenizer(row["article"], add_special_tokens=False).input_ids
        budget = token_limit(len(rows)) - overhead
        if budget < 128:
            continue
        rows.append(
            {"text": chat_text(tokenizer, tokenizer.decode(article[:budget]), row["highlights"])}
        )
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} samples to {out}")


def calibrate(model_dir: Path, prompts: Path, out: Path | None = None) -> None:
    """Calibrate the BF16 checkpoint and store its scales under its key."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    texts = [
        json.loads(line)["text"]
        for line in prompts.read_text(encoding="utf-8").splitlines()
        if line
    ]
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map={"": "cuda:0"}, trust_remote_code=True
    ).eval()
    expected = quantized_names(cfg)
    wanted = set(expected)
    amax: dict[str, float] = {}
    tokens: dict[str, list[int]] = {}

    def hook(name: str, expert: int):
        def record(_module, inputs):
            value = float(inputs[0].detach().abs().amax())
            amax[name] = max(amax.get(name, 0.0), value)
            if name.endswith(".down"):
                counts = tokens.setdefault(name, [0] * int(cfg["num_experts"]))
                counts[expert] += inputs[0].reshape(-1, inputs[0].shape[-1]).shape[0]

        return record

    handles = []
    for module_name, module in model.named_modules():
        found = scale_name(module_name) if isinstance(module, torch.nn.Linear) else None
        if found is not None and found[0] in wanted:
            handles.append(module.register_forward_pre_hook(hook(*found)))
    try:
        with torch.no_grad():
            for text in texts:
                ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
                model(ids.to(model.device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    missing = [name for name in expected if not amax.get(name, 0.0) > 0]
    if missing:
        raise RuntimeError(f"no calibrated activation amax for {missing}")
    idle = {name: sum(c == 0 for c in counts) for name, counts in tokens.items() if 0 in counts}
    print(f"experts that received no calibration token, per layer: {idle}")
    scales = outlier_scales({name: amax[name] / FP8_E4M3_MAX for name in expected})
    print("fp32 projections:", [name for name, value in scales.items() if value is None])
    path = out or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    table[scale_key(cfg)] = {"final_norm_head": final_norm_head(norm), "scales": scales}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {scale_key(cfg)!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--model-dir", type=Path, required=True)
    fetch.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--prompts", type=Path, required=True)
    run.add_argument("--out", type=Path, default=None, help="scale file (default: the family file)")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_prompts(args.model_dir, args.out)
    else:
        calibrate(args.model_dir, args.prompts, args.out)


if __name__ == "__main__":
    main()
