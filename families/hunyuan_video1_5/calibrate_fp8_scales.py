# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the HunyuanVideo 1.5 transformer.

Runs the Diffusers pipeline in BF16 over fixed calibration prompts and seeds at 480x848
(``RUNS``: all prompts at 33 frames and the first three at the default 121 frames), records
``max(abs(input))`` of every recipe projection over all denoising steps (both
classifier-free guidance passes), and writes ``amax / 448`` per projection into
``fp8_activation_scales.json`` under the model config key, with the checkpoint identity. A
projection whose input is above ``OUTLIER_RATIO`` times the median of its kind is written as
``null`` (stays BF16). Users never run this; only a new checkpoint needs it.

    python -m families.hunyuan_video1_5.calibrate_fp8_scales CHECKPOINT_DIR
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from families.hunyuan_video1_5.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    OUTLIER_RATIO,
    checkpoint_identity,
    kind,
    projections,
    scale_key,
)
from families.hunyuan_video1_5.weights import read_safetensors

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
HEIGHT = 480
WIDTH = 848
# (frames, prompts) per calibration run; the seed of a prompt is 1000 + its index in the run.
RUNS = ((33, PROMPTS), (121, PROMPTS[:3]))
STEPS = 20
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


def calibrate(root: Path, runs=RUNS) -> tuple[dict, dict[str, float]]:
    """Run the pipeline and return the transformer config and ``max(abs(input))`` per linear."""
    import numpy as np
    import torch
    from diffusers import HunyuanVideo15Pipeline
    from transformers import Qwen2_5_VLTextModel, T5EncoderModel

    text_encoder = Qwen2_5_VLTextModel.from_pretrained(
        root / "text_encoder", torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    text_encoder_2 = T5EncoderModel.from_pretrained(
        root / "text_encoder_2", torch_dtype=torch.float32, attn_implementation="eager"
    )
    pipe = HunyuanVideo15Pipeline.from_pretrained(
        root,
        torch_dtype=torch.bfloat16,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.guider = pipe.guider.new(guidance_scale=GUIDANCE)
    config = dict(pipe.transformer.config)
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
    with torch.inference_mode():
        for frames, prompts in runs:
            latent_frames = (frames - 1) // 4 + 1
            for index, prompt in enumerate(prompts):
                noise = np.random.default_rng(1000 + index).standard_normal(
                    (1, 32, latent_frames, HEIGHT // 16, WIDTH // 16), dtype=np.float32
                )
                pipe(
                    prompt=prompt,
                    height=HEIGHT,
                    width=WIDTH,
                    num_frames=frames,
                    num_inference_steps=STEPS,
                    latents=torch.from_numpy(noise).to("cuda", torch.bfloat16),
                    output_type="latent",
                )
    for handle in handles:
        handle.remove()
    # Read the identity from the checkpoint file: the pipeline holds BF16 copies of FP32 weights.
    identity = checkpoint_identity(
        read_safetensors(root / "transformer", prefixes=(IDENTITY_TENSOR,))[IDENTITY_TENSOR]
    )
    return {**config, "identity": identity}, {name: float(v) for name, v in amax.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    config, amax = calibrate(args.checkpoint)
    names = projections(config["num_layers"])
    scales = scales_from_amax(amax, names)
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[scale_key(config)] = {"identity": config["identity"], "scales": scales}
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(scale_key(config), sum(v is None for v in scales.values()), "outliers of", len(scales))


if __name__ == "__main__":
    main()
