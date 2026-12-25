# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of the Olmo Hybrid decoder.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.olmo_hybrid.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Needs Transformers 5.8.1 (the version the E2E reference pins) and ModelOpt. Each JSONL
line holds plain ``text`` or ``messages``; the base checkpoint has no chat template, so
the turns are joined with blank lines. The original checkpoint runs in PyTorch (BF16)
under ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the first ``--max-tokens``
tokens of each sample. The file stores ``input_quantizer.amax / 448`` of every quantized
decoder projection; a scale more than 20 times the median of its projection kind is
stored as ``null`` (that projection stays BF16).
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
    FULL_ATTENTION_PROJECTIONS,
    LINEAR_ATTENTION_PROJECTIONS,
    MLP_PROJECTIONS,
)


OUTLIER_RATIO = 20.0
STEMS = FULL_ATTENTION_PROJECTIONS + LINEAR_ATTENTION_PROJECTIONS + MLP_PROJECTIONS
_PROJECTION = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(stem) for stem in STEMS) + r")$"
)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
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


def projection_name(module_name: str) -> str | None:
    """``layers.N.<stem>`` of a quantized decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layers.{match.group(1)}.{match.group(2)}"


def render(sample: dict) -> str:
    """Plain ``text``, or the ``messages`` contents joined by blank lines."""
    if "text" in sample:
        return sample["text"]
    return "\n\n".join(message["content"] for message in sample["messages"] if message["content"])


def calibrate(
    model_dir: Path, samples: list[dict], max_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration; return the stored entry (outliers as None) and the raw scales."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import ModelConfig, read_json
    from .quantization import final_norm_head, projection_names, scale_key

    cfg = ModelConfig.from_dict(read_json(model_dir / "config.json"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                ids = tokenizer(
                    render(sample), add_special_tokens=False, return_tensors="pt"
                ).input_ids
                calibration_model(input_ids=ids[:, :max_tokens].cuda())

    quant_cfg = {
        **mtq.FP8_DEFAULT_CFG,
        "quant_cfg": [
            *mtq.FP8_DEFAULT_CFG["quant_cfg"],
            {"quantizer_name": "*lm_head*", "enable": False},
        ],
    }
    model = mtq.quantize(model, quant_cfg, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        key = projection_name(name)
        if key is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[key] = float(amax) / FP8_E4M3_MAX
    expected = projection_names(cfg)
    if sorted(scales) != sorted(expected):
        missing = sorted(set(expected) - set(scales))
        raise RuntimeError(
            f"calibrated {len(scales)} projections, expected {len(expected)}: {missing[:4]}"
        )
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
        "--prompts", type=Path, required=True, help="JSONL with text or messages per line"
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
