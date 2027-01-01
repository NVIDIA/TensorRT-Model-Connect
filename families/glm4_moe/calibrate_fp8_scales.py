# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the FP8 activation scales of a GLM-4 MoE checkpoint.

Not used when building an engine. Calibrate each supported checkpoint once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.glm4_moe.calibrate_fp8_scales fetch \\
        --model-dir <original BF16 checkpoint> --out prompts.jsonl
    python -m families.glm4_moe.calibrate_fp8_scales calibrate \\
        --model-dir <original BF16 checkpoint> --prompts prompts.jsonl

``fetch`` writes 512 cnn_dailymail training articles with their highlights in the model's chat
template (448 of up to 512 tokens, 64 of up to 1,024). ``calibrate`` runs the BF16 model in
PyTorch over them and records the largest absolute input of every quantized projection (the
ModelOpt ``max`` statistic): q/k/v, the attention output, the MLP gate/up, the dense or shared
down projection, and the routed down projection over the tokens routed to each expert. It
stores ``amax / 448`` under the checkpoint key, and ``null`` for a down input above
``OUTLIER_RATIO`` x the median of its kind (it stays BF16). ``fetch`` needs network access;
``calibrate`` needs a GPU with room for the BF16 model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    expected_names,
    outlier_scales,
    scale_key,
    scale_name,
)

_DATASET = "abisee/cnn_dailymail"
_TRAIN_SHARD = "3.0.0/train-00000-of-00003.parquet"
_SAMPLES = 512
# Linear modules of a decoder layer and the activation scale their input sets.
LINEAR_INPUTS = {
    "self_attn.q_proj": "qkv",
    "self_attn.k_proj": "qkv",
    "self_attn.v_proj": "qkv",
    "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate_up",
    "mlp.up_proj": "gate_up",
    "mlp.down_proj": "down",
    "mlp.shared_experts.gate_proj": "gate_up",
    "mlp.shared_experts.up_proj": "gate_up",
    "mlp.shared_experts.down_proj": "down",
}


def token_limit(index: int) -> int:
    """Every eighth sample is a long one, so the static scales cover longer contexts."""
    return 1024 if index % 8 == 7 else 512


def chat_ids(tokenizer, article: str, highlights: str) -> list[int]:
    """Token IDs of one sample: a summarization request and its reference answer."""
    request = "Summarize the following news article.\n\n" + article
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": request}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(prompt + highlights, add_special_tokens=False)


def fetch_prompts(model_dir: Path, out: Path) -> None:
    """Write the calibration samples as JSONL token IDs."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    path = hf_hub_download(_DATASET, _TRAIN_SHARD, repo_type="dataset")
    rows = []
    for row in pq.read_table(path).to_pylist():
        if len(rows) == _SAMPLES:
            break
        overhead = len(chat_ids(tokenizer, "", row["highlights"]))
        budget = token_limit(len(rows)) - overhead
        if budget < 128:
            continue
        article = tokenizer.decode(
            tokenizer.encode(row["article"], add_special_tokens=False)[:budget]
        )
        rows.append({"ids": chat_ids(tokenizer, article, row["highlights"])})
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} samples to {out}")


def record_amax(model, samples: list[list[int]]) -> tuple[dict[str, float], dict]:
    """Largest input per quantized projection input; tokens routed to each expert."""
    import torch

    amax: dict[str, float] = {}
    counts: dict[int, list[int]] = {}

    def note(name: str, value) -> None:
        amax[name] = max(amax.get(name, 0.0), float(value))

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        """The reference expert loop with the routed down-input statistics recorded."""
        layer = self.calibration_layer
        tokens = counts.setdefault(layer, [0] * self.num_experts)
        output = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            token_idx, slot = torch.where(top_k_index == expert)
            if token_idx.numel() == 0:
                continue
            tokens[expert] += int(token_idx.numel())
            gate, up = torch.nn.functional.linear(
                hidden_states[token_idx], self.gate_up_proj[expert]
            ).chunk(2, dim=-1)
            inner = self.act_fn(gate) * up
            note(scale_name(layer, "experts_down"), inner.abs().amax())
            result = torch.nn.functional.linear(inner, self.down_proj[expert])
            result = result * top_k_weights[token_idx, slot, None]
            output.index_add_(0, token_idx, result.to(output.dtype))
        return output

    handles = []
    layers = model.model.layers
    for index, layer in enumerate(layers):
        for path, kind in LINEAR_INPUTS.items():
            module = layer
            for part in path.split("."):
                module = getattr(module, part, None)
                if module is None:
                    break
            if module is None:
                continue
            name = scale_name(index, kind)
            handles.append(
                module.register_forward_pre_hook(
                    lambda _m, args, name=name: note(name, args[0].abs().amax())
                )
            )
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts.calibration_layer = index
    experts_class = type(
        next(layer.mlp.experts for layer in layers if hasattr(layer.mlp, "experts"))
    )
    original = experts_class.forward
    experts_class.forward = experts_forward
    try:
        with torch.inference_mode():
            for ids in samples:
                model(input_ids=torch.tensor([ids], device=model.device))
    finally:
        experts_class.forward = original
        for handle in handles:
            handle.remove()
    return amax, counts


def calibrate(model_dir: Path, prompts: Path, out: Path | None = None) -> None:
    """Calibrate the BF16 checkpoint and store its scales under its key."""
    import torch
    from transformers import AutoModelForCausalLM

    from .config import load_config

    config = load_config(model_dir)
    samples = [
        json.loads(line)["ids"] for line in prompts.read_text(encoding="utf-8").splitlines() if line
    ]
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True
    )
    model = model.cuda().eval()
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    key = scale_key(config, norm)
    amax, counts = record_amax(model, samples)
    names = expected_names(config)
    missing = [name for name in names if not amax.get(name, 0.0) > 0]
    if missing:
        raise RuntimeError(f"no calibrated activation amax for {missing}")
    idle = {layer: sum(c == 0 for c in values) for layer, values in counts.items() if 0 in values}
    print(f"experts that received no calibration token, per layer: {idle}")
    scales = outlier_scales({name: amax[name] / FP8_E4M3_MAX for name in names})
    print("unquantized down projections:", [n for n, value in scales.items() if value is None])
    path = out or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {"samples": len(samples), "scales": scales}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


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
