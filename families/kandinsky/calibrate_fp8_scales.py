# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Kandinsky 2.1 decoder UNet.

Not used when building an engine. Users never run this; builds read the committed
``fp8_activation_scales.json``::

    python -m families.kandinsky.calibrate_fp8_scales --model-dir <decoder> --prior-dir <prior>

The official prior (``kandinsky-community/kandinsky-2-1-prior``) turns each calibration prompt
into image and negative image embeddings. The tool then runs the Diffusers FP32 decoder
pipeline at 512x512 with the default 50 steps and guidance 4, puts a forward pre-hook on every
UNet Conv2d that ``quantization.is_quantized`` selects and records ``max(abs(input))`` over all
UNet calls (the statistic of ModelOpt's max calibration). It stores ``amax / 448`` under the
key of the UNet model config and image size (see ``quantization.scale_key``). It needs a GPU.

Prompts are the first ``--prompts`` of the public Parti prompts after a seeded shuffle. The
first 256 prompts are kept for calibration, so held-out evaluation prompts can be taken after
them.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, is_quantized, scale_key

# Defaults of KandinskyPipeline and KandinskyPriorPipeline.
STEPS = 50
GUIDANCE_SCALE = 4.0
PROMPTS = 128
HEIGHT = WIDTH = 512
_PROMPT_REPO = "nateraw/parti-prompts"
_PROMPT_FILE = "PartiPrompts.tsv"
_CALIBRATION_POOL = 256
SEED = 1000


def parti_prompts(tsv_path: Path) -> list[str]:
    """Parti prompts of 10 to 300 characters, without duplicates, shuffled with a fixed seed."""
    with open(tsv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    unique: list[str] = []
    seen: set[str] = set()
    for row in rows:
        prompt = row["Prompt"].strip()
        if 10 < len(prompt) < 300 and prompt not in seen:
            seen.add(prompt)
            unique.append(prompt)
    random.Random(0).shuffle(unique)
    return unique


def select_prompts(tsv_path: Path, count: int) -> list[str]:
    """The first ``count`` calibration prompts; the pool limit keeps the rest for evaluation."""
    if not 0 < count <= _CALIBRATION_POOL:
        raise ValueError(f"--prompts must be in 1..{_CALIBRATION_POOL}")
    return parti_prompts(tsv_path)[:count]


def download_prompts() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(_PROMPT_REPO, _PROMPT_FILE, repo_type="dataset"))


def calibrate(model_dir: Path, prior_dir: Path, prompts: int, steps: int, output: Path) -> None:
    """Calibrate the quantized UNet convolutions and store their scales under the model key."""
    import torch
    from diffusers import KandinskyPipeline, KandinskyPriorPipeline

    texts = select_prompts(download_prompts(), prompts)
    prior = KandinskyPriorPipeline.from_pretrained(prior_dir, torch_dtype=torch.float32).to("cuda")
    prior.set_progress_bar_config(disable=True)
    embeddings = []
    with torch.inference_mode():
        for index, text in enumerate(texts):
            result = prior(text, generator=torch.Generator("cuda").manual_seed(SEED + index))
            embeddings.append((result.image_embeds, result.negative_image_embeds))
    del prior
    torch.cuda.empty_cache()

    pipeline = KandinskyPipeline.from_pretrained(model_dir, torch_dtype=torch.float32).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    layers = {
        name: module
        for name, module in pipeline.unet.named_modules()
        if isinstance(module, torch.nn.Conv2d) and is_quantized(name)
    }
    amax: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(_module, args) -> None:
            value = args[0].detach().abs().amax().float()
            amax[name] = value if name not in amax else torch.maximum(amax[name], value)

        return hook

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in layers.items()]
    try:
        with torch.inference_mode():
            for index, (text, (positive, negative)) in enumerate(zip(texts, embeddings)):
                pipeline(
                    text,
                    image_embeds=positive,
                    negative_image_embeds=negative,
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=steps,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=torch.Generator("cpu").manual_seed(SEED + index),
                    output_type="pt",
                )
                if index % 16 == 0:
                    print(f"calibrated prompt {index + 1}/{len(texts)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(amax) != set(layers):
        raise RuntimeError(f"{len(set(layers) - set(amax))} quantized layers never ran")
    scales = {name: float(value) / FP8_E4M3_MAX for name, value in amax.items()}
    if not all(0 < scale < float("inf") for scale in scales.values()):
        raise RuntimeError("calibration produced a zero or non-finite activation scale")
    table = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    key = scale_key(pipeline.unet.config, HEIGHT, WIDTH)
    table[key] = dict(sorted(scales.items()))
    output.write_text(json.dumps(dict(sorted(table.items())), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=PROMPTS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    import torch

    args = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    calibrate(args.model_dir, args.prior_dir, args.prompts, args.steps, args.output)


if __name__ == "__main__":
    main()
