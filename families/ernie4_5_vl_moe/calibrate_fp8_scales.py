# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the FP8 expert activation scales of an ERNIE 4.5 VL checkpoint.

Not used when building an engine. Calibrate each supported checkpoint once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.ernie4_5_vl_moe.calibrate_fp8_scales fetch \\
        --model-dir <original BF16 checkpoint> --out prompts.jsonl
    python -m families.ernie4_5_vl_moe.calibrate_fp8_scales calibrate \\
        --model-dir <original BF16 checkpoint> --prompts prompts.jsonl

``fetch`` writes 512 cnn_dailymail training articles with their highlights in the model's chat
template (448 of up to 512 tokens, 64 of up to 1024). ``calibrate`` runs the BF16 model in
PyTorch over them and records the largest absolute input of the routed text experts of every
MoE layer: the gate/up input over all tokens routed to the bank and the down input over the
tokens routed to each expert (the ModelOpt ``max`` statistic; ModelOpt does not wrap the
fused 3-D expert parameters). It stores ``amax / 448`` per layer, bank and projection under the
checkpoint key and ``null`` for a down projection above ``OUTLIER_RATIO`` x its bank median
(it stays unquantized). ``fetch`` needs network access; ``calibrate`` needs a GPU with room for
the BF16 model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    BANKS,
    FP8_E4M3_MAX,
    outlier_scales,
    scale_key,
    scale_name,
)

_DATASET = "abisee/cnn_dailymail"
_TRAIN_SHARD = "3.0.0/train-00000-of-00003.parquet"
_SAMPLES = 512
_CALIBRATED_BANKS = ("text",)


def token_limit(index: int) -> int:
    """Every eighth sample is a long one, so the static scales cover longer contexts."""
    return 1024 if index % 8 == 7 else 512


def chat_ids(model_dir: Path, article: str, highlights: str) -> list[int]:
    """Token IDs of one sample: a summarization request and its reference answer."""
    from sentencepiece import SentencePieceProcessor
    from transformers.utils.chat_template_utils import render_jinja_template

    config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    request = "Summarize the following news article.\n\n" + article
    rendered, _ = render_jinja_template(
        [[{"role": "user", "content": [{"type": "text", "text": request}]}]],
        chat_template=config["chat_template"],
        add_generation_prompt=True,
        options={"thinking_mode": False},
    )
    tokenizer = SentencePieceProcessor(model_file=str(model_dir / "tokenizer.model"))
    cls = config["cls_token"]
    if not rendered[0].startswith(cls):
        raise ValueError("ERNIE VL chat template does not start with the class token")
    head = rendered[0].removeprefix(cls)
    return [tokenizer.piece_to_id(cls), *tokenizer.encode(head), *tokenizer.encode(highlights)]


def fetch_prompts(model_dir: Path, out: Path) -> None:
    """Write the calibration samples as JSONL token IDs."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from sentencepiece import SentencePieceProcessor

    tokenizer = SentencePieceProcessor(model_file=str(model_dir / "tokenizer.model"))
    path = hf_hub_download(_DATASET, _TRAIN_SHARD, repo_type="dataset")
    rows = []
    for row in pq.read_table(path).to_pylist():
        if len(rows) == _SAMPLES:
            break
        overhead = len(chat_ids(model_dir, "", row["highlights"]))
        budget = token_limit(len(rows)) - overhead
        if budget < 128:
            continue
        article = tokenizer.decode(tokenizer.encode(row["article"])[:budget])
        rows.append({"ids": chat_ids(model_dir, article, row["highlights"])})
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} samples to {out}")


def load_model(model_dir: Path):
    """The BF16 Transformers model on the GPU (the published layout predates the class)."""
    import torch
    from transformers import Ernie4_5_VL_MoeConfig, Ernie4_5_VL_MoeForConditionalGeneration

    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    del raw["model_type"]
    text_experts, vision_experts = raw["moe_num_experts"]
    if text_experts != vision_experts:
        raise ValueError("the Transformers model requires equal text and vision expert counts")
    raw["moe_num_experts"] = text_experts
    model = Ernie4_5_VL_MoeForConditionalGeneration.from_pretrained(
        model_dir,
        config=Ernie4_5_VL_MoeConfig.from_dict(raw),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    return model.cuda().eval()


def expert_amax(model, samples: list[list[int]]) -> tuple[dict[str, float], dict]:
    """Largest routed-expert input per MoE layer, bank and projection; tokens per expert."""
    import torch
    from transformers.models.ernie4_5_vl_moe import modeling_ernie4_5_vl_moe as modeling

    amax: dict[str, float] = {}
    counts: dict[tuple[int, int], list[int]] = {}

    def note(name: str, value) -> None:
        amax[name] = max(amax.get(name, 0.0), float(value))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        """The reference expert loop with the input statistics recorded."""
        layer, bank = self.calibration_tag
        note(scale_name(layer, bank, "gate_up"), hidden_states.abs().amax())
        tokens = counts.setdefault((layer, bank), [0] * self.num_experts)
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
            note(scale_name(layer, bank, "down"), inner.abs().amax())
            result = torch.nn.functional.linear(inner, self.down_proj[expert])
            result = result * top_k_weights[token_idx, slot, None]
            output.index_add_(0, token_idx, result.to(output.dtype))
        return output

    original = modeling.Ernie4_5_VL_MoeMoeExperts.forward
    modeling.Ernie4_5_VL_MoeMoeExperts.forward = forward
    try:
        for index, layer in enumerate(model.model.language_model.layers):
            if hasattr(layer.mlp, "text_moe"):
                layer.mlp.text_moe.experts.calibration_tag = (index, 0)
                layer.mlp.vision_moe.experts.calibration_tag = (index, 1)
        with torch.no_grad():
            for ids in samples:
                tokens = torch.tensor([ids], device=model.device)
                zeros = torch.zeros_like(tokens, dtype=torch.int32)
                model(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    mm_token_type_ids=zeros,
                    moe_mm_token_type_ids=zeros,
                )
    finally:
        modeling.Ernie4_5_VL_MoeMoeExperts.forward = original
    return amax, counts


def calibrate(model_dir: Path, prompts: Path, out: Path | None = None) -> None:
    """Calibrate the BF16 checkpoint and store its scales under its key."""
    from .config import CheckpointConfig

    config = CheckpointConfig.from_document(
        json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    ).text
    samples = [
        json.loads(line)["ids"] for line in prompts.read_text(encoding="utf-8").splitlines() if line
    ]
    model = load_model(model_dir)
    norm = model.model.language_model.norm.weight.detach().float().cpu().numpy()
    key = scale_key(config, norm)
    amax, counts = expert_amax(model, samples)
    banks = [BANKS.index(name) for name in _CALIBRATED_BANKS]
    expected = [
        scale_name(layer, bank, projection)
        for layer in range(1, config.layers)
        for bank in banks
        for projection in ("gate_up", "down")
    ]
    missing = [name for name in expected if not amax.get(name, 0.0) > 0]
    if missing:
        raise RuntimeError(f"no calibrated activation amax for {missing}")
    idle = {
        f"{layer}.{BANKS[bank]}": sum(c == 0 for c in values)
        for (layer, bank), values in counts.items()
        if bank in banks and 0 in values
    }
    print(f"experts that received no calibration token, per layer and bank: {idle}")
    scales = outlier_scales({name: amax[name] / FP8_E4M3_MAX for name in expected})
    print("unquantized down projections:", [n for n, value in scales.items() if value is None])
    path = out or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {"banks": list(_CALIBRATED_BANKS), "scales": scales}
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
