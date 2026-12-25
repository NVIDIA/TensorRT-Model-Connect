# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Kandinsky 2.2 decoder UNet.

Not used when building an engine. Users never run this; builds read the committed
``fp8_activation_scales.json``::

    python -m families.kandinsky22.calibrate_fp8_scales --model-dir <decoder> --prior-dir <prior>

The decoder only takes image embeddings, so the official Kandinsky 2.2 prior
(``kandinsky-community/kandinsky-2-2-prior``) turns the calibration prompts into image and
negative image embeddings first. The tool then runs the Diffusers FP32 decoder pipeline at
512x512 with the default 50 steps and guidance 4, puts a forward pre-hook on every Conv2d and
Linear that ``quantization.is_quantized`` selects and records ``max(abs(input))`` over all
UNet calls (the statistic of ModelOpt's max calibration). It stores ``amax / 448`` under the
key of the UNet model config (see ``quantization.scale_key``). It needs a GPU.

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

# Defaults of KandinskyV22Pipeline and KandinskyV22PriorPipeline.
STEPS = 50
GUIDANCE_SCALE = 4.0
PROMPTS = 128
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


def prior_embeddings(prior_dir: Path, prompts: list[str], seed: int = SEED):
    """Image and negative image embeddings of ``prompts`` from the official prior (FP32)."""
    import torch
    from diffusers import KandinskyV22PriorPipeline

    prior = KandinskyV22PriorPipeline.from_pretrained(
        prior_dir, local_files_only=True, torch_dtype=torch.float32
    ).to("cuda")
    prior.set_progress_bar_config(disable=True)
    positive, negative = [], []
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            output = prior(prompt, generator=torch.Generator("cuda").manual_seed(seed + index))
            positive.append(output.image_embeds.float().cpu())
            negative.append(output.negative_image_embeds.float().cpu())
    del prior
    torch.cuda.empty_cache()
    return torch.cat(positive), torch.cat(negative)


def record_amax(pipeline, positive, negative, names, steps=STEPS, seed=SEED):
    """Largest absolute input of each named UNet layer over the decoder runs of the embeddings."""
    import torch

    modules = dict(pipeline.unet.named_modules())
    amax: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(_module, args) -> None:
            value = args[0].detach().abs().amax().float()
            amax[name] = value if name not in amax else torch.maximum(amax[name], value)

        return hook

    handles = [modules[name].register_forward_pre_hook(make_hook(name)) for name in names]
    try:
        with torch.inference_mode():
            for index in range(len(positive)):
                device = pipeline.device
                pipeline(
                    image_embeds=positive[index : index + 1].to(device),
                    negative_image_embeds=negative[index : index + 1].to(device),
                    height=512,
                    width=512,
                    num_inference_steps=steps,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=torch.Generator("cpu").manual_seed(seed + index),
                    output_type="latent",
                )
                if index % 16 == 0:
                    print(f"calibrated embedding {index + 1}/{len(positive)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(amax) != set(names):
        raise RuntimeError(f"{len(set(names) - set(amax))} layers never ran during calibration")
    return {name: float(value) for name, value in amax.items()}


def calibrate(model_dir: Path, prior_dir: Path, prompts: int, steps: int, output: Path) -> None:
    """Calibrate the quantized UNet layers and store their scales under the model key."""
    import torch
    from diffusers import KandinskyV22Pipeline

    texts = select_prompts(download_prompts(), prompts)
    positive, negative = prior_embeddings(prior_dir, texts)
    pipeline = KandinskyV22Pipeline.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float32
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    names = sorted(
        name
        for name, module in pipeline.unet.named_modules()
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)) and is_quantized(name)
    )
    amax = record_amax(pipeline, positive, negative, names, steps)
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    if not all(0 < scale < float("inf") for scale in scales.values()):
        raise RuntimeError("calibration produced a zero or non-finite activation scale")
    table = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    key = scale_key(pipeline.unet.config)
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
