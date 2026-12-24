# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 input scales of the ACE-Step v1.5 XL Turbo DiT.

Runs the Diffusers ``AceStepPipeline`` (BF16, the same reference as the family E2E test)
over real music captions, all eight Turbo steps, records ``max(abs(input))`` of every recipe
projection with forward pre-hooks (the statistic of ModelOpt max calibration) and writes
``amax / 448`` to ``fp8_activation_scales.json`` under ``quantization.MODEL_KEY``. A
projection whose scale is above ``OUTLIER_RATIO`` times the median of its kind is stored as
``null`` (stays BF16). Users never run this; the build reads the committed table.

    python -m families.ace_step.calibrate_fp8_scales <checkpoint dir> [--output PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    FP8_E4M3_MAX,
    MODEL_KEY,
    PROJECTIONS,
    SCALES_PATH,
    projection_names,
    projection_stem,
)

OUTLIER_RATIO = 20.0
# First calibration seed; caption i uses seed CALIBRATION_SEED + i (the tests use 42).
CALIBRATION_SEED = 1000
CAPTIONS = (
    "Upbeat funk groove with slap bass, wah guitar, tight drums and a brass section.",
    "Slow ambient soundscape with evolving pads, soft piano notes and distant reverb.",
    "Energetic drum and bass track with fast breakbeats and a deep rolling bassline.",
    "Acoustic folk song with fingerpicked guitar, harmonica and a warm male voice.",
    "Epic orchestral film score with timpani, soaring strings and French horns.",
    "Lo-fi hip hop beat with dusty vinyl crackle, mellow keys and laid-back drums.",
    "Heavy metal riff with distorted guitars, double kick drums and aggressive energy.",
    "Classical solo piano piece in a romantic style, expressive and melancholic.",
    "Reggae track with offbeat guitar skanks, a warm bassline and relaxed groove.",
    "Bright pop song with catchy female vocals, synth chords and a four-on-the-floor beat.",
    "Minimal techno with a hypnotic kick, crisp hi-hats and a filtered synth loop.",
    "Bossa nova with nylon guitar, soft brushed percussion and a gentle flute melody.",
    "Celtic folk tune with fiddle, tin whistle, bodhran and a lively dance rhythm.",
    "Dark cinematic trailer music with deep booms, risers and tense string ostinatos.",
    "Smooth R&B ballad with electric piano, soulful vocals and a slow groove.",
    "Country song with twangy telecaster, pedal steel guitar and a steady shuffle.",
    "Latin salsa with congas, timbales, piano montuno and a bright horn section.",
    "Chiptune video game music with square wave leads and fast arpeggios.",
    "Blues rock with a gritty electric guitar solo, Hammond organ and bass.",
    "Indian classical raga with sitar, tabla and a tanpura drone.",
    "Trap beat with booming 808 bass, rapid hi-hat rolls and a dark melody.",
    "Baroque string quartet in a lively allegro with harpsichord continuo.",
    "Dreamy shoegaze with washed-out guitars, airy vocals and steady drums.",
    "Afrobeat groove with polyrhythmic percussion, horns and a funky guitar.",
    "Gospel choir singing a joyful hymn with organ and hand claps.",
    "Deep house track with a warm bassline, soulful vocal chops and soft pads.",
    "Punk rock song with fast power chords, shouted vocals and loud drums.",
    "Meditative music with Tibetan singing bowls, soft drones and wind chimes.",
    "Big band swing with walking bass, brass hits and a clarinet solo.",
    "Synthpop with analog synthesizers, gated reverb drums and a catchy hook.",
    "Flamenco with passionate Spanish guitar, hand claps and cajon.",
    "Children's lullaby with music box, soft glockenspiel and gentle strings.",
)


def calibrate(checkpoint: Path, captions=CAPTIONS, *, filter_outliers: bool = True):
    """Run the Diffusers pipeline and return ``amax / 448`` per recipe projection."""
    import torch
    from diffusers import AceStepPipeline

    from .tests.test_e2e import _noise

    pipeline = AceStepPipeline.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    modules = dict(pipeline.transformer.named_modules())
    names = projection_names()
    absent = [name for name in names if name not in modules]
    if absent:
        raise RuntimeError(f"{len(absent)} recipe projections are not in the DiT: {absent[:3]}")
    amax: dict[str, float] = {}

    def hook(name):
        def record(_module, args):
            value = float(args[0].detach().abs().max().float())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    with torch.inference_mode():
        for index, caption in enumerate(captions):
            latents = torch.from_numpy(_noise(CALIBRATION_SEED + index)).to(
                "cuda", dtype=torch.bfloat16
            )
            pipeline(
                prompt=caption,
                lyrics="",
                audio_duration=30.0,
                num_inference_steps=8,
                guidance_scale=1.0,
                shift=3.0,
                latents=latents,
                output_type="latent",
            )
    for handle in handles:
        handle.remove()
    missing = sorted(name for name in names if amax.get(name, 0.0) <= 0)
    if missing:
        raise RuntimeError(f"{len(missing)} projections saw no input (first: {missing[:3]})")
    scales = {name: amax[name] / FP8_E4M3_MAX for name in sorted(names)}
    return outlier_filtered(scales) if filter_outliers else scales


def outlier_filtered(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its kind with ``None``."""
    import statistics

    medians = {
        stem: statistics.median(v for n, v in scales.items() if projection_stem(n) == stem)
        for stem in PROJECTIONS
    }
    return {
        name: None if value > OUTLIER_RATIO * medians[projection_stem(name)] else value
        for name, value in scales.items()
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "checkpoint", type=Path, help="ACE-Music/acestep-v15-xl-turbo-diffusers snapshot"
    )
    parser.add_argument("--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args(argv)
    scales = calibrate(args.checkpoint)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[MODEL_KEY] = scales
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
