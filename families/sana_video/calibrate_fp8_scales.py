# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer step: calibrate the static FP8 input scales of the SANA-Video denoiser.

Runs the Diffusers ``SanaVideoPipeline`` (BF16 denoiser) on real prompts at
the default 832x480, 81-frame geometry (all solver steps, both guidance
branches) and records ``max(abs(input)) / 448`` of the ``RECIPE``
projections of every transformer block (the ModelOpt ``FP8_DEFAULT_CFG`` max
statistic). The table is written to ``fp8_activation_scales.json`` under the
model-config key with the checkpoint identity. Users never run this.

    python -m families.sana_video.calibrate_fp8_scales MODEL_DIR [--steps 50]
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from .model import Weights
from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    RECIPE,
    checkpoint_identity,
    scale_key,
)

PROMPTS = (
    "A cat slowly stretches on a sunny windowsill, then curls up to sleep. Motion score: 20.",
    "Waves crash against black volcanic rocks at sunset, spray rising into the air. Motion score: 40.",
    "A red vintage car drives along a winding coastal road, the camera follows from behind. Motion score: 50.",
    "A chef chops green onions on a wooden board in a busy kitchen. Motion score: 30.",
    "Snow falls gently on a quiet village street lit by warm lamps at night. Motion score: 10.",
    "A hummingbird hovers next to a pink flower, wings blurred, then darts away. Motion score: 60.",
    "A paper boat floats down a rain-filled gutter past fallen leaves. Motion score: 30.",
    "Time-lapse of clouds rolling over green mountains in the morning light. Motion score: 40.",
    "A golden retriever runs across a meadow chasing a frisbee. Motion score: 70.",
    "An astronaut walks slowly on the dusty surface of the moon, Earth in the sky. Motion score: 20.",
    "A street musician plays violin in a subway station as people pass by. Motion score: 30.",
    "Close-up of coffee being poured into a white cup, steam rising. Motion score: 20.",
    "A koi fish swims in a clear pond among lily pads. Motion score: 30.",
    "A hot air balloon rises over a desert canyon at dawn. Motion score: 20.",
    "A child blows bubbles in a park, bubbles drifting in the wind. Motion score: 40.",
    "A train crosses a stone bridge over a misty valley in autumn. Motion score: 50.",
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
                height=480,
                width=832,
                frames=81,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
                use_resolution_binning=False,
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
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=6.0)
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    import torch
    from diffusers import SanaVideoPipeline

    pipeline = SanaVideoPipeline.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    with torch.inference_mode():
        amax = collect_amax(pipeline, PROMPTS[: args.prompts], args.steps, args.guidance)
    transformer = pipeline.transformer
    with ExitStack() as stack:
        # The identity comes from the stored weights, as the engine build reads them.
        identity = Weights(args.model_dir / "transformer", stack)[IDENTITY_TENSOR]
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[scale_key(transformer.config)] = {
        "identity": checkpoint_identity(identity),
        "scales": scale_table(
            {name: value for name, value in amax.items() if name.split(".", 2)[2] in RECIPE}
        ),
    }
    args.output.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {len(amax)} scales to {args.output}")


if __name__ == "__main__":
    main()
