# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the AuraFlow denoiser.

Runs the Diffusers ``AuraFlowPipeline`` in BF16 over real prompts and records
``max(abs(input))`` of every calibrated projection over all denoising steps and both guidance
branches (the statistic of ModelOpt's max calibration). The result is stored as ``amax / 448``
under the model config key in ``fp8_activation_scales.json``. Users never run this.

Usage::

    python -m families.aura_flow.calibrate_fp8_scales --model-dir SNAPSHOT \\
        --output families/aura_flow/fp8_activation_scales.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import FP8_E4M3_MAX, calibration_names, scale_key

# Calibration prompts; the held-out prompts of the quality study are different.
PROMPTS = (
    "A photo of a lighthouse on a rocky coast at dawn, waves crashing, warm light.",
    "A bowl of ramen with a soft-boiled egg, green onions and steam, top view.",
    "An astronaut riding a horse on the surface of the moon, digital art.",
    "A cozy reading nook with a window seat, rain outside, soft lamp light.",
    "A portrait of an old fisherman with a white beard, dramatic side lighting.",
    "A futuristic city skyline at night with flying cars and neon signs.",
    "A watercolor painting of a cherry blossom tree beside a small wooden bridge.",
    "A macro photo of a dew drop on a green leaf, shallow depth of field.",
    "A red vintage bicycle leaning against a yellow wall in a narrow street.",
    "A mountain lake reflecting snowy peaks under a clear blue sky.",
    "A cute corgi wearing sunglasses sitting on a beach towel.",
    "A medieval castle on a hill surrounded by fog, oil painting.",
    "A plate of colorful macarons arranged in a spiral on a marble table.",
    "A sign that says 'OPEN 24 HOURS' glowing above a small diner at night.",
    "A tiger walking through tall grass in golden evening light.",
    "A minimalist living room with a white sofa, a plant and large windows.",
    "A steampunk airship floating above Victorian rooftops, detailed illustration.",
    "A child flying a kite on a green hill under fluffy clouds.",
    "A close-up of a hummingbird drinking nectar from a red flower.",
    "An ancient library with tall wooden shelves and sunbeams through dust.",
    "A bowl of fresh fruit with grapes, apples and a pineapple, still life.",
    "A snowy village with wooden houses and warm lights in the windows.",
    "A pixel art scene of a knight fighting a dragon.",
    "A scientist in a white lab coat looking at a glowing test tube.",
    "A hot air balloon festival over a desert canyon at sunrise.",
    "A black and white photo of a jazz musician playing a saxophone.",
    "A koi pond with orange and white fish under lily pads, top view.",
    "A chocolate cake with strawberries and powdered sugar on a wooden board.",
    "A robot gardener watering tomato plants in a greenhouse.",
    "A cyberpunk street market with umbrellas, rain and glowing signs.",
    "A field of sunflowers under a stormy sky, wide angle.",
    "A paper origami crane on a desk next to a cup of tea.",
)


def load_pipeline(model_dir: Path):
    import torch
    from diffusers import AuraFlowPipeline
    from transformers import UMT5EncoderModel

    # The checkpoint stores only shared.weight; its legacy config disables tying.
    encoder = UMT5EncoderModel.from_pretrained(
        model_dir / "text_encoder",
        dtype=torch.bfloat16,
        local_files_only=True,
        tie_word_embeddings=True,
    )
    pipe = AuraFlowPipeline.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        text_encoder=encoder,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def record_maxima(transformer, names):
    """Register pre-hooks that keep ``max(abs(input))`` of every named module."""
    import torch

    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())
    missing = [name for name in names if name not in modules]
    if missing:
        raise KeyError(f"transformer has no module {missing[:3]}")
    handles = []
    for name in names:

        def hook(_module, args, name=name):
            value = float(args[0].detach().abs().amax().float())
            if not torch.isfinite(torch.tensor(value)):
                raise FloatingPointError(f"non-finite input to {name}")
            maxima[name] = max(maxima[name], value)

        handles.append(modules[name].register_forward_pre_hook(hook))
    return maxima, handles


def calibrate(model_dir, prompts, *, steps=50, guidance=3.5, size=768, seed=0, pipe=None):
    """Return the model config key and ``max(abs(input))`` of every calibrated projection."""
    import torch

    pipe = pipe or load_pipeline(Path(model_dir))
    config = pipe.transformer.config
    names = calibration_names(config.num_mmdit_layers, config.num_single_dit_layers)
    maxima, handles = record_maxima(pipe.transformer, names)
    try:
        for index, prompt in enumerate(prompts):
            with torch.inference_mode():
                pipe(
                    prompt=prompt,
                    negative_prompt="",
                    height=size,
                    width=size,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=torch.Generator("cpu").manual_seed(seed + index),
                )
    finally:
        for handle in handles:
            handle.remove()
    unseen = [name for name, value in maxima.items() if value <= 0]
    if unseen:
        raise RuntimeError(f"no calibration data reached {unseen[:3]}")
    return scale_key(dict(config)), maxima


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    args = parser.parse_args(argv)
    key, maxima = calibrate(args.model_dir, PROMPTS, steps=args.steps, guidance=args.guidance)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[key] = {name: value / FP8_E4M3_MAX for name, value in sorted(maxima.items())}
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(maxima)} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
