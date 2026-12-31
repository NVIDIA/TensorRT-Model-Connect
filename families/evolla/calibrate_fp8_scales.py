# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Evolla language model.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.evolla.calibrate_fp8_scales --model-dir <checkpoint> --samples <jsonl>

Each line of the samples file is ``{"amino_acids": ..., "question": ...}`` with an optional
``"foldseek"`` structure string. The original checkpoint runs in PyTorch (FP32, as the E2E
reference), each sample is a protein question in the published prompt template with a greedy
answer of ``--new-tokens`` tokens, and a forward pre-hook on every language decoder projection
records the largest absolute input (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max
calibration). The file stores ``amax / 448``; a scale more than 20 times the median of its
projection kind is stored as ``null`` (that projection stays fp16).
"""

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    PREFIX,
    PROJECTIONS,
    final_norm_head,
    projections,
    scale_key,
)

SYSTEM_PROMPT = "You are an AI expert that can answer any questions about protein."
_PROJECTION = re.compile(
    "^" + re.escape(PREFIX) + r"\.(\d+)\.(" + "|".join(map(re.escape, PROJECTIONS)) + r")$"
)


def projection_name(module_name):
    """The scale-table name of a language decoder projection module, else None."""
    match = _PROJECTION.match(module_name)
    return None if match is None else f"{PREFIX}.{match.group(1)}.{match.group(2)}"


def drop_outliers(scales):
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result = dict(scales)
    for stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def calibrate(model_dir, samples, new_tokens):
    """Record the projection input ranges over ``samples``; return the entry and raw scales."""
    import torch
    from transformers import EvollaForProteinText2Text, EvollaProcessor

    model = EvollaForProteinText2Text.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float32
    )
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    processor = EvollaProcessor.from_pretrained(model_dir, local_files_only=True)
    amax = {}
    hooks = []
    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is None:
            continue

        def record(_, inputs, name=name):
            value = float(inputs[0].detach().abs().amax().float())
            amax[name] = max(amax.get(name, 0.0), value)

        hooks.append(module.register_forward_pre_hook(record))
    expected = projections(model.config)
    if len(hooks) != len(expected):
        raise RuntimeError(f"found {len(hooks)} evolla projections, expected {len(expected)}")
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            sequence = sample["amino_acids"]
            protein = {
                "aa_seq": sequence,
                "foldseek": sample.get("foldseek") or "#" * len(sequence),
            }
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": sample["question"]},
            ]
            inputs = processor(
                proteins=[protein],
                messages_list=[messages],
                protein_max_length=256,
                text_max_length=512,
                return_tensors="pt",
            ).to(model.device)
            model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
            if (index + 1) % 16 == 0:
                print(f"calibrated {index + 1}/{len(samples)} samples", flush=True)
    for hook in hooks:
        hook.remove()
    if set(amax) != set(expected) or not all(value > 0 for value in amax.values()):
        raise RuntimeError("an evolla projection saw no calibration data")
    raw = {name: amax[name] / FP8_E4M3_MAX for name in expected}
    entry = {
        "final_norm_head": final_norm_head(model.model.norm.weight.cpu()),
        "samples": len(samples),
        "new_tokens": new_tokens,
        "scales": drop_outliers(raw),
    }
    return {scale_key(model.config): entry}, raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True, help="JSONL protein questions")
    parser.add_argument("--count", type=int, default=128, help="samples to use")
    parser.add_argument("--new-tokens", type=int, default=64, help="generated answer tokens")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    parser.add_argument("--raw", type=Path, help="also write the scales before outlier removal")
    args = parser.parse_args(argv)
    lines = args.samples.read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in lines if line.strip()][: args.count]
    entries, raw = calibrate(args.model_dir, samples, args.new_tokens)
    table = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    table.update(entries)
    args.out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if args.raw is not None:
        args.raw.write_text(json.dumps(raw, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    dropped = [
        name for entry in entries.values() for name, v in entry["scales"].items() if v is None
    ]
    print(f"wrote {len(raw)} scales to {args.out}; unquantized outliers: {dropped}")


if __name__ == "__main__":
    main()
