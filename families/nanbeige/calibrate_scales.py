# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Nanbeige decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.nanbeige.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``messages`` (a user turn and an assistant turn, rendered
with the checkpoint's chat template) or plain ``text``. The original checkpoint
runs in PyTorch (BF16, Transformers Llama layers looped ``num_loops`` times as
the engine does) over the first ``--max-tokens`` tokens of each sample. A
forward pre-hook on every quantized projection (gate, up, down) records
``max(|input|)`` per loop pass (the statistic of ModelOpt max calibration; ModelOpt keeps one quantizer
per module, which the loop passes share). The file stores ``amax / 448`` per
pass; a scale more than 20 times the median of its projection kind is stored as
``null`` (that pass stays BF16).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    STEMS,
    scale_name,
)


OUTLIER_RATIO = 20.0
_PROJECTION = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(hf) for hf, _ in PROJECTIONS) + r")$"
)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for _, stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def projection_name(module_name: str, loop: int) -> str | None:
    """``loop.L.layer.N.<stem>`` of a quantized decoder projection module, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return scale_name(loop, int(match.group(1)), STEMS[match.group(2)])


def render(tokenizer, sample: dict) -> list[int]:
    """Token ids of plain ``text`` (with BOS) or of ``messages`` in the chat template."""
    if "text" in sample:
        return tokenizer(sample["text"], add_special_tokens=True).input_ids
    turns = [
        {"role": message["role"], "content": message["content"] or "Continue."}
        for message in sample["messages"]
    ]
    text = tokenizer.apply_chat_template(turns, tokenize=False)
    return tokenizer(text, add_special_tokens=False).input_ids


def reference_model(model_dir: Path):
    """The BF16 checkpoint as Transformers Llama layers (no checkpoint code is run)."""
    import torch
    from safetensors.torch import load_file
    from transformers.models.llama.modeling_llama import LlamaConfig, LlamaForCausalLM

    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config = LlamaConfig(
        vocab_size=raw["vocab_size"],
        hidden_size=raw["hidden_size"],
        intermediate_size=raw["intermediate_size"],
        num_hidden_layers=raw["num_hidden_layers"],
        num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=raw["num_key_value_heads"],
        head_dim=raw["head_dim"],
        hidden_act=raw["hidden_act"],
        max_position_embeddings=raw["max_position_embeddings"],
        rms_norm_eps=raw["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": float(raw["rope_theta"])},
        tie_word_embeddings=raw.get("tie_word_embeddings", False),
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(dtype=torch.bfloat16)
    state = {}
    for shard in sorted(model_dir.glob("model*.safetensors")):
        state.update(load_file(str(shard)))
    model.load_state_dict(state, strict=True)
    return model.cuda().eval(), raw


def looped_logits(model, raw: dict, ids, loop_hook=None):
    """Logits of every position of ``ids`` [1, T] with the decoder looped ``num_loops`` times."""
    import torch
    from transformers.masking_utils import create_causal_mask

    hidden = model.model.embed_tokens(ids)
    positions = torch.arange(ids.shape[1], device=ids.device)
    mask = create_causal_mask(
        config=model.config,
        inputs_embeds=hidden,
        attention_mask=None,
        cache_position=positions,
        past_key_values=None,
        position_ids=positions[None],
    )
    rope = model.model.rotary_emb(hidden, position_ids=positions[None])
    loops = int(raw.get("num_loops", 1))
    for loop in range(loops):
        if loop_hook is not None:
            loop_hook(loop)
        for layer in model.model.layers:
            hidden = layer(
                hidden, attention_mask=mask, position_embeddings=rope, position_ids=positions[None]
            )
        if not raw.get("skip_loop_final_norm", False) or loop + 1 == loops:
            hidden = model.model.norm(hidden)
    return model.lm_head(hidden)


def calibrate(
    model_dir: Path, samples: list[dict], max_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Record the activation amax of every projection pass; return the entry and the raw scales."""
    import torch
    from transformers import AutoTokenizer

    from .config import read_config, read_json
    from .quantization import final_norm_head, scale_key

    cfg = read_config(read_json(model_dir / "config.json"), None)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model, raw = reference_model(model_dir)
    amax: dict[str, float] = {}
    state = {"loop": 0}

    def hook(name):
        def record(module, args):
            key = projection_name(name, state["loop"])
            value = float(args[0].detach().abs().amax())
            amax[key] = max(amax.get(key, 0.0), value)

        return record

    handles = [
        module.register_forward_pre_hook(hook(name))
        for name, module in model.named_modules()
        if projection_name(name, 0) is not None
    ]
    try:
        with torch.no_grad():
            for sample in samples:
                ids = torch.tensor([render(tokenizer, sample)[:max_tokens]], device="cuda")
                looped_logits(model, raw, ids, lambda loop: state.update(loop=loop))
    finally:
        for handle in handles:
            handle.remove()
    expected = cfg.num_loops * cfg.layers * len(PROJECTIONS)
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projection passes, expected {expected}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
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
