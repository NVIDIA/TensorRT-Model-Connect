# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calibrate the static FP8 input scales of the Kandinsky 5 feed-forward input projections.

Runs the publisher's BF16 Diffusers pipeline (guided, 50 steps, 1024x1024) on Parti prompts
and records ``max(abs(input))`` of every recipe projection over all steps and both guidance
branches. The scale is ``amax / 448``. The 24 calibration prompts are disjoint from the
prompts that the README quality numbers use. Needs one GPU with about 40 GB of memory::

    python -m families.kandinsky5.calibrate_fp8_scales CHECKPOINT
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .quantization import FP8_E4M3_MAX, MODEL_KEY, SCALES_PATH, projection_names


def parti_prompts() -> list[str]:
    """Parti prompts in a fixed shuffled order; the first entries are the calibration set."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("nateraw/parti-prompts", "PartiPrompts.tsv", repo_type="dataset")
    with open(path, encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    prompts, seen = [], set()
    for row in rows:
        text = row["Prompt"].strip()
        if 10 < len(text) < 300 and text not in seen and text.isascii():
            seen.add(text)
            prompts.append(text)
    random.Random(0).shuffle(prompts)
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompts", type=int, default=24)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args()

    import torch
    from diffusers import Kandinsky5T2IPipeline

    pipeline = Kandinsky5T2IPipeline.from_pretrained(
        args.checkpoint, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    modules = dict(pipeline.transformer.named_modules())
    amax: dict[str, torch.Tensor] = {}

    def record(name):
        def hook(_module, inputs):
            value = inputs[0].detach().abs().amax().float()
            amax[name] = value if name not in amax else torch.maximum(amax[name], value)

        return hook

    hooks = [modules[name].register_forward_pre_hook(record(name)) for name in projection_names()]
    with torch.inference_mode():
        for index, prompt in enumerate(parti_prompts()[: args.prompts]):
            pipeline(
                prompt,
                height=1024,
                width=1024,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator("cuda").manual_seed(1000 + index),
                output_type="latent",
            )
    for hook in hooks:
        hook.remove()
    scales = {name: float(amax[name]) / FP8_E4M3_MAX for name in projection_names()}
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[MODEL_KEY] = scales
    args.output.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {MODEL_KEY} to {args.output}")


if __name__ == "__main__":
    main()
