# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the LDM text-to-image UNet.

Not used when building an engine. Run it once per supported model and commit the updated
``fp8_activation_scales.json``::

    python -m families.ldm_text2im.calibrate_fp8_scales --model-dir <ldm-text2im-large-256>

The tool loads the pipeline in PyTorch (fp32), puts a forward pre-hook on every Conv2d and Linear
that ``quantization.is_quantized`` selects, denoises the calibration prompts over the whole DDIM
schedule (every other prompt with classifier-free guidance, so the unconditional pass is seen) and
records ``max(abs(input))`` of each layer over all UNet calls. This is the statistic ModelOpt's
max calibration keeps. It stores ``amax / 448`` next to the ``max(abs(weight))`` of each layer
under the model key (see ``quantization.scale_key``). It needs a GPU and the pipeline
requirements (``diffusers``).

Prompts are the first ``--prompts`` of the public Parti prompts after a seeded shuffle. The
shuffle puts the 256 first prompts aside for calibration, so held-out evaluation prompts can be
taken after them.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, quantized_names, scale_key

_STEPS = 50
_GUIDANCE_SCALES = (1.0, 6.0)
_PROMPTS = 128
_PROMPT_REPO = "nateraw/parti-prompts"
_PROMPT_FILE = "PartiPrompts.tsv"
_CALIBRATION_POOL = 256
_SEED = 1000


def select_prompts(tsv_path: Path, count: int) -> list[str]:
    """The first ``count`` calibration prompts of a Parti prompts file.

    Prompts of 10 to 300 characters, without duplicates, shuffled with a fixed seed.
    ``count`` may not exceed the calibration pool, which keeps the rest for evaluation.
    """
    if not 0 < count <= _CALIBRATION_POOL:
        raise ValueError(f"--prompts must be in 1..{_CALIBRATION_POOL}")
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
    return unique[:count]


def _download_prompts() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(_PROMPT_REPO, _PROMPT_FILE, repo_type="dataset"))


def calibrate(model_dir: Path, steps: int, prompts: int) -> tuple[str, dict]:
    """Record the layer input maxima; return the model key and its table entry."""
    import torch
    from diffusers import LDMTextToImagePipeline
    from diffusers.models.attention_processor import AttnProcessor

    texts = select_prompts(_download_prompts(), prompts)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = LDMTextToImagePipeline.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float32
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    # The engine exports the classic attention processor; calibrate the same math.
    pipeline.unet.set_attn_processor(AttnProcessor())
    unet = pipeline.unet.eval()
    key = scale_key(unet.config)
    names = quantized_names(unet)
    modules = dict(unet.named_modules())
    amax = dict.fromkeys(names, 0.0)

    def record(name):
        def hook(_module, inputs):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return hook

    handles = [modules[name].register_forward_pre_hook(record(name)) for name in names]
    try:
        for index, text in enumerate(texts):
            generator = torch.Generator().manual_seed(_SEED + index)
            latents = torch.randn((1, 4, 32, 32), generator=generator).cuda()
            with torch.no_grad():
                pipeline(
                    text,
                    num_inference_steps=steps,
                    guidance_scale=_GUIDANCE_SCALES[index % len(_GUIDANCE_SCALES)],
                    eta=0.0,
                    latents=latents,
                    output_type="np",
                )
    finally:
        for handle in handles:
            handle.remove()
    silent = [name for name, value in amax.items() if not value > 0]
    if silent:
        raise RuntimeError(f"{len(silent)} layers saw no input, e.g. {silent[:3]}")
    entry = {
        "activation_scales": {name: amax[name] / FP8_E4M3_MAX for name in names},
        "weight_amax": {
            name: float(modules[name].weight.detach().float().abs().max()) for name in names
        },
    }
    return key, entry


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=_STEPS)
    parser.add_argument("--prompts", type=int, default=_PROMPTS)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    )
    args = parser.parse_args(argv)
    key, entry = calibrate(args.model_dir, args.steps, args.prompts)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[key] = entry
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(entry['activation_scales'])} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
