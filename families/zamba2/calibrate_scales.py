# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Zamba2 decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.zamba2.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``text``. The original checkpoint runs in PyTorch (BF16,
``Zamba2ForCausalLM`` of Transformers, as in the E2E reference; no checkpoint
code is run) over the first ``--max-tokens`` tokens of each sample. A forward
pre-hook on every quantized projection records ``max(|input|)`` (the statistic
of ModelOpt max calibration); the projections of a shared transformer block
are recorded per hybrid layer that runs them. The file stores ``amax / 448`` per
projection pass; a scale more than 20 times the median of its kind is stored
as ``null`` (that pass stays BF16).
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
    HYBRID_LAYER_STEMS,
    LAYER_STEMS,
    SHARED_STEMS,
    layer_scale_name,
    scale_names,
    shared_scale_name,
)


OUTLIER_RATIO = 20.0
_LAYER = re.compile(
    r"model\.layers\.(\d+)\.(?:(?:mamba_decoder\.)?mamba\.("
    + "|".join(LAYER_STEMS)
    + r")|("
    + "|".join(HYBRID_LAYER_STEMS)
    + r"))"
)
_SHARED = re.compile(
    r"model\.layers\.\d+\.shared_transformer\.(?:self_attn|feed_forward)\.("
    + "|".join(SHARED_STEMS)
    + r")"
)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for stem in LAYER_STEMS + HYBRID_LAYER_STEMS + SHARED_STEMS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def projection_name(module_name: str, run: int | None) -> str | None:
    """Scale name of a quantized projection module (shared ones per ``run``), else None."""
    match = _LAYER.fullmatch(module_name)
    if match is not None:
        return layer_scale_name(int(match.group(1)), match.group(2) or match.group(3))
    match = _SHARED.fullmatch(module_name)
    if match is not None:
        return None if run is None else shared_scale_name(run, match.group(1))
    return None


def is_projection(module_name: str) -> bool:
    return _LAYER.fullmatch(module_name) is not None or _SHARED.fullmatch(module_name) is not None


def reference_model(model_dir: Path):
    """The BF16 checkpoint as Transformers ``Zamba2ForCausalLM``."""
    import torch
    from transformers import Zamba2ForCausalLM

    model = Zamba2ForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    return model.cuda().eval()


def record_scales(model, cfg, token_lists: list[list[int]]) -> dict[str, float]:
    """``amax(input) / 448`` of every projection pass of ``model`` over ``token_lists``."""
    import torch

    amax: dict[str, float] = {}
    state: dict[str, int | None] = {"run": None}

    def hook(name):
        def record(module, args):
            key = projection_name(name, state["run"])
            value = float(args[0].detach().abs().amax().float())
            amax[key] = max(amax.get(key, 0.0), value)

        return record

    handles = []
    hooked = set()
    for name, module in model.named_modules(remove_duplicate=False):
        # A shared block is one module reached from several hybrid layers: hook it once.
        if is_projection(name) and id(module) not in hooked:
            hooked.add(id(module))
            handles.append(module.register_forward_pre_hook(hook(name)))
    for run, layer in enumerate(cfg.hybrid_layer_ids):
        handles.append(
            model.model.layers[layer].register_forward_pre_hook(
                lambda module, args, run=run: state.update(run=run)
            )
        )
    try:
        with torch.no_grad():
            for ids in token_lists:
                model(torch.tensor([ids], device="cuda"))
    finally:
        for handle in handles:
            handle.remove()
    expected = set(scale_names(cfg))
    if set(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projection passes, expected {len(expected)}")
    return {name: value / FP8_E4M3_MAX for name, value in amax.items()}


def calibrate(
    model_dir: Path, samples: list[dict], max_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Record the activation amax of every projection pass; return the entry and the raw scales."""
    from tokenizers import Tokenizer

    from .config import read_config, read_json
    from .quantization import final_norm_head, scale_key

    cfg = read_config(read_json(model_dir / "config.json"), None)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    model = reference_model(model_dir)
    token_lists = [
        tokenizer.encode(sample["text"], add_special_tokens=True).ids[:max_tokens]
        for sample in samples
    ]
    scales = record_scales(model, cfg, token_lists)
    norm = model.model.final_layernorm.weight.detach().float().cpu().numpy()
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
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with text per line")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=256, help="Use the first N samples")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples[: args.limit], args.max_tokens, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
