# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the CogVideoX transformer.

Runs the Diffusers ``CogVideoXPipeline`` in FP16 over fixed calibration prompts and seeds at
the checkpoint's native size (49 frames at 480x720 for CogVideoX-2b), records
``max(abs(input))`` of every recipe projection over all denoising steps (both
classifier-free guidance passes), and writes ``amax / 448`` per projection into
``fp8_activation_scales.json`` under the model config key, with the checkpoint identity. A
projection whose input is above ``OUTLIER_RATIO`` times the median of its kind is written as
``null`` (keeps the build precision). Users never run this; only a new checkpoint needs it.

    python -m families.cogvideo.calibrate_fp8_scales CHECKPOINT_DIR
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from families.cogvideo.checkpoint import SafetensorsDirectory, load_checkpoint
from families.cogvideo.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    OUTLIER_RATIO,
    checkpoint_identity,
    kind,
    projections,
    scale_key,
)

PROMPTS = (
    "A red fox trots through fresh snow in a pine forest at dawn, soft light.",
    "Waves crash against black volcanic rocks under a stormy sky, slow motion.",
    "A chef tosses vegetables in a flaming wok in a busy restaurant kitchen.",
    "Aerial shot over a winding river through autumn hills, golden hour.",
    "A little girl blows dandelion seeds in a sunny meadow, close-up.",
    "A neon-lit city street at night in the rain, people with umbrellas walk by.",
    "An astronaut floats inside a space station and waves at the camera.",
    "A hummingbird hovers near a bright pink flower, macro shot.",
    "Two horses gallop along a beach at sunset, water splashing.",
    "A potter shapes clay on a spinning wheel, hands in focus.",
    "Time-lapse of clouds rolling over snowy mountain peaks.",
    "A cat stretches on a windowsill next to a potted plant, afternoon light.",
    'A chalkboard in a cafe reads "FRESH COFFEE" in white chalk letters.',
    "A vintage train crosses a stone bridge in a green valley, steam rising.",
    "An old fisherman repairs a net on a wooden dock, harbor in the background.",
    "Colorful paint drops fall into water and swirl, high-speed footage.",
)
# The seed of a prompt is SEED_BASE + its index.
SEED_BASE = 1000
STEPS = 50
GUIDANCE = 6.0


def scales_from_amax(amax: dict[str, float], names: list[str]) -> dict[str, float | None]:
    """``amax / 448`` per projection; outliers of their kind become ``None``."""
    missing = [name for name in names if not amax.get(name, 0) > 0]
    if missing:
        raise RuntimeError(
            f"calibration saw no input for {len(missing)} projections: {missing[:3]}"
        )
    groups: dict[str, list[float]] = {}
    for name in names:
        groups.setdefault(kind(name), []).append(amax[name])
    medians = {key: statistics.median(values) for key, values in groups.items()}
    return {
        name: None
        if amax[name] > OUTLIER_RATIO * medians[kind(name)]
        else amax[name] / FP8_E4M3_MAX
        for name in names
    }


def calibrate(root: Path, prompts=PROMPTS, steps: int = STEPS) -> dict[str, float]:
    """Run the pipeline and return ``max(abs(input))`` of every transformer-block linear."""
    import torch
    from diffusers import CogVideoXPipeline

    pipe = CogVideoXPipeline.from_pretrained(str(root), torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    config = pipe.transformer.config
    num_frames = int(config.sample_frames)
    height = int(config.sample_height) * pipe.vae_scale_factor_spatial
    width = int(config.sample_width) * pipe.vae_scale_factor_spatial
    amax: dict[str, torch.Tensor] = {}

    def hook(name):
        def record(_module, args):
            value = args[0].detach().abs().amax().float()
            amax[name] = torch.maximum(amax[name], value) if name in amax else value

        return record

    handles = [
        module.register_forward_pre_hook(hook(name))
        for name, module in pipe.transformer.named_modules()
        if name.startswith("transformer_blocks.") and isinstance(module, torch.nn.Linear)
    ]
    latent_shape = (
        1,
        (num_frames - 1) // pipe.vae_scale_factor_temporal + 1,
        int(config.in_channels),
        height // pipe.vae_scale_factor_spatial,
        width // pipe.vae_scale_factor_spatial,
    )
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            latents = torch.randn(
                latent_shape, generator=torch.Generator("cpu").manual_seed(SEED_BASE + index)
            ).to("cuda", torch.float16)
            pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=GUIDANCE,
                latents=latents,
                output_type="latent",
            )
    for handle in handles:
        handle.remove()
    return {name: float(value) for name, value in amax.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    config = load_checkpoint(args.checkpoint).transformer
    weights = SafetensorsDirectory(args.checkpoint / "transformer")
    try:
        identity = checkpoint_identity(weights[IDENTITY_TENSOR])
    finally:
        weights.close()
    amax = calibrate(args.checkpoint)
    names = projections(config.num_layers)
    scales = scales_from_amax(amax, names)
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    key = scale_key(config.num_heads, config.head_dim, config.num_layers)
    table[key] = {"identity": identity, "scales": scales}
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(key, sum(v is None for v in scales.values()), "outliers of", len(scales))


if __name__ == "__main__":
    main()
