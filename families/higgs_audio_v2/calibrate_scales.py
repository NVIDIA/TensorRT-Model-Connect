# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the static activation maxima of the Higgs TTS 2 decoder.

Not used when building an engine. Calibrate each supported checkpoint and commit the updated
``activation_amax.json``::

    python -m families.higgs_audio_v2.calibrate_scales --model-dir <checkpoint> \
        --prompts <text file, one utterance per line>

The original checkpoint runs in PyTorch (float32) through greedy speech generation of each
utterance (``--steps`` decoder steps), so the text projections see the prompt and the audio
projections see generated codes. Forward pre-hooks record ``max(abs(input))`` of every decoder
projection, the statistic of ModelOpt max calibration; FP8 builds divide it by 448 and NVFP4
builds by 6 x 448. The dual feed-forward blocks see only their own positions, as in the
engine, where the other block's rows are discarded. A maximum above 20 times the median of its
kind is stored as ``null`` (that projection stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_AMAX_FILENAME, PROJECTIONS, final_norm_head, scale_key

OUTLIER_RATIO = 20.0
SYSTEM = "Generate audio following instruction."
_MODULE = re.compile(
    r"^model\.layers\.(\d+)\.(" + "|".join(re.escape(stem) for stem in PROJECTIONS) + r")$"
)


def drop_outliers(amax: dict[str, float]) -> dict[str, float | None]:
    """Replace a maximum above ``OUTLIER_RATIO`` x the median of its kind with None."""
    result: dict[str, float | None] = dict(amax)
    for stem in PROJECTIONS:
        kind = {name: value for name, value in amax.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def calibrate(model_dir: Path, prompts: list[str], steps: int) -> dict:
    """Record the input maxima; return the activation-file entry of this checkpoint."""
    import torch
    from transformers import AutoTokenizer, HiggsAudioV2ForConditionalGeneration

    model = HiggsAudioV2ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    amax: dict[str, float] = {}

    def record(name):
        def hook(_module, args):
            if args[0].numel():
                amax[name] = max(amax.get(name, 0.0), float(args[0].detach().abs().max()))

        return hook

    for name, module in model.named_modules():
        if _MODULE.match(name):
            module.register_forward_pre_hook(record(name))
    with torch.inference_mode():
        for prompt in prompts:
            ids = tokenizer.apply_chat_template(
                [dict(role="system", content=SYSTEM), dict(role="user", content=prompt)],
                tokenize=True,
                add_generation_prompt=True,
            )["input_ids"]
            ids = torch.tensor([ids], device="cuda")
            model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=steps,
                do_sample=False,
                ras_win_len=None,
                ras_win_max_num_repeat=None,
            )
    config = model.config.to_dict()
    expected = {
        f"model.layers.{layer}.{stem}"
        for layer in range(config["num_hidden_layers"])
        for stem in PROJECTIONS
    }
    missing = sorted(expected - amax.keys())
    if missing:
        raise RuntimeError(f"calibration did not reach {missing[:4]}")
    norm = model.model.norm.weight.detach().float().cpu().numpy()
    return {
        "key": scale_key(config),
        "final_norm_head": final_norm_head(norm),
        "input_amax": dict(sorted(drop_outliers(amax).items())),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_AMAX_FILENAME
    )
    args = parser.parse_args(argv)
    prompts = [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
    entry = calibrate(args.model_dir, prompts, args.steps)
    table = json.loads(args.out.read_text()) if args.out.is_file() else {}
    table[entry.pop("key")] = entry
    args.out.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
