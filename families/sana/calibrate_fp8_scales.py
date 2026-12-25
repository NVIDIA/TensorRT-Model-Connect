# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer step: calibrate the static FP8 input scales of the Sana DiT.

Runs the Diffusers BF16 ``SanaPipeline`` on real prompts (all solver steps,
both guidance branches) and records ``max(abs(input)) / 448`` of the
``RECIPE`` projections of every transformer block (the ModelOpt
``FP8_DEFAULT_CFG`` max statistic). The table is written to
``fp8_activation_scales.json`` under the model-config key with the checkpoint
identity. Users never run this.

    python -m families.sana.calibrate_fp8_scales MODEL_DIR [--steps 20] [--guidance 4.5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    RECIPE,
    checkpoint_identity,
    scale_key,
)

PROMPTS = (
    "A cat sleeping on a sunny windowsill",
    "A mountain lake reflecting snowy peaks at dawn",
    "A vintage red car parked on a cobblestone street",
    "A plate of sushi on a black slate board",
    "An oil painting of a ship in rough seas",
    "A child flying a kite on a windy beach",
    "A dense tropical rainforest with a waterfall",
    "A robot playing chess in a park",
    "A medieval castle on a hill at sunset",
    "A glass of orange juice with ice cubes, studio photo",
    "A hummingbird drinking from a pink flower",
    "A snowy village with lit windows at night",
    "A desert with sand dunes and a camel caravan",
    "A close-up of a dew-covered spider web",
    "An anime girl with blue hair in a school uniform",
    "A steampunk airship above the clouds",
    "A basket of fresh vegetables at a farmers market",
    "A golden retriever puppy playing with a ball",
    "A neon-lit arcade full of retro games",
    "A minimalist living room with a large window",
    "A black and white photo of a jazz musician playing saxophone",
    "A fantasy dragon perched on a cliff",
    "A hot air balloon festival over green hills",
    "A slice of chocolate cake with strawberries",
    "A koi pond with lily pads in a Japanese garden",
    "A busy train station in the 1920s",
    "A surfer riding a giant wave",
    "A pixel art castle with a moat",
    "A macro photo of a honeybee on lavender",
    "An abstract painting with bold geometric shapes",
    "A wolf howling at the full moon",
    "A cup of latte with heart-shaped foam art on a wooden table",
)


def calibratable(name: str, module) -> bool:
    """Block projections that can become FP8 GEMMs (Linear or dense 1x1 Conv2d)."""
    import torch

    if not name.startswith("transformer_blocks."):
        return False
    if isinstance(module, torch.nn.Linear):
        return True
    return (
        isinstance(module, torch.nn.Conv2d) and module.kernel_size == (1, 1) and module.groups == 1
    )


def collect_amax(pipeline, prompts, steps: int, guidance: float, seed: int = 0) -> dict[str, float]:
    """``max(abs(input))`` of every calibratable projection over all denoiser calls."""
    import torch

    amax: dict[str, float] = {}
    handles = []
    for name, module in pipeline.transformer.named_modules():
        if calibratable(name, module):

            def hook(_module, inputs, name=name):
                value = float(inputs[0].detach().abs().amax().float())
                amax[name] = max(amax.get(name, 0.0), value)

            handles.append(module.register_forward_pre_hook(hook))
    try:
        for index, prompt in enumerate(prompts):
            generator = torch.Generator("cuda").manual_seed(seed + index)
            pipeline(
                prompt,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
                output_type="latent",
            )
    finally:
        for handle in handles:
            handle.remove()
    return amax


def scale_table(amax: dict[str, float]) -> dict[str, float | None]:
    """Input scales ``amax / 448``; a projection that never saw a nonzero input gets ``null``."""
    return {
        name: (value / FP8_E4M3_MAX if value > 0 else None) for name, value in sorted(amax.items())
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=4.5)
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    import torch
    from diffusers import SanaPipeline

    pipeline = SanaPipeline.from_pretrained(
        args.model_dir, local_files_only=True, variant="bf16", torch_dtype=torch.bfloat16
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    with torch.inference_mode():
        amax = collect_amax(pipeline, PROMPTS[: args.prompts], args.steps, args.guidance)
    transformer = pipeline.transformer
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[scale_key(transformer.config)] = {
        "identity": checkpoint_identity(transformer.patch_embed.proj.bias.detach().float().cpu()),
        "scales": scale_table(
            {name: value for name, value in amax.items() if name.split(".", 2)[2] in RECIPE}
        ),
    }
    args.output.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {len(amax)} scales to {args.output}")


if __name__ == "__main__":
    main()
