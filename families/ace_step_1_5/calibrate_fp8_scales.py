# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 input scales of the ACE-Step 1.5 DiT.

Runs the upstream PyTorch pipeline (BF16 Qwen3 text encoder and Turbo DiT, the same
code as the family E2E reference) over real music captions and seeds, all eight Turbo
steps, records ``max(abs(input))`` of every recipe projection with forward pre-hooks
(the statistic of ModelOpt max calibration) and writes ``amax / 448`` to
``fp8_activation_scales.json`` under ``quantization.MODEL_KEY``. A projection whose scale is
above ``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` (stays BF16).
Users never run this; the build reads the committed table.

    python -m families.ace_step_1_5.calibrate_fp8_scales <checkpoint dir> [--output PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import FP8_E4M3_MAX, MODEL_KEY, PROJECTIONS, SCALES_PATH, projection_names

OUTLIER_RATIO = 20.0
_EMPTY_LYRIC = "# Languages\nen\n\n# Lyric\n<|endoftext|>"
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


def _kind(name: str) -> str:
    return name.split(".", 3)[3]


def calibrate(
    checkpoint: Path, captions=CAPTIONS, seeds=(0,), *, filter_outliers: bool = True
) -> dict[str, float | None]:
    """Run the PyTorch pipeline and return ``amax / 448`` per recipe projection."""
    import torch
    from transformers import AutoTokenizer, Qwen3Model

    from .tests.test_e2e import _format_caption, _load_reference_dit, _noise

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint / "Qwen3-Embedding-0.6B", local_files_only=True
    )
    text_encoder = Qwen3Model.from_pretrained(
        checkpoint / "Qwen3-Embedding-0.6B", local_files_only=True, dtype=torch.bfloat16
    ).to("cuda")
    dit = _load_reference_dit(checkpoint / "acestep-v15-turbo", torch.bfloat16).to("cuda")
    text_encoder.eval()
    dit.eval()
    names = set(projection_names())
    amax: dict[str, float] = {}

    def hook(name):
        def record(_module, args):
            value = float(args[0].detach().abs().max().float())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    handles = [
        module.register_forward_pre_hook(hook(name))
        for name, module in dit.named_modules()
        if name in names
    ]
    if len(handles) != len(names):
        raise RuntimeError(f"found {len(handles)} of {len(names)} recipe projections in the DiT")
    silence = (
        torch.load(
            checkpoint / "acestep-v15-turbo/silence_latent.pt",
            map_location="cuda",
            weights_only=True,
        )
        .transpose(1, 2)[:, :750, :]
        .to(torch.bfloat16)
        .contiguous()
    )
    lyric_ids = tokenizer(_EMPTY_LYRIC).input_ids
    with torch.inference_mode():
        for caption in captions:
            ids = tokenizer(_format_caption(caption), truncation=True, max_length=256).input_ids
            text = text_encoder(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state
            lyric = text_encoder.get_input_embeddings()(torch.tensor([lyric_ids], device="cuda"))
            for seed in seeds:
                noise = torch.from_numpy(_noise(seed)).to("cuda", dtype=torch.bfloat16)
                dit.prepare_noise = lambda ctx, s, noise=noise: noise
                dit.generate_audio(
                    text_hidden_states=text,
                    text_attention_mask=torch.ones(
                        (1, len(ids)), dtype=torch.bfloat16, device="cuda"
                    ),
                    lyric_hidden_states=lyric,
                    lyric_attention_mask=torch.ones(
                        (1, len(lyric_ids)), dtype=torch.bfloat16, device="cuda"
                    ),
                    refer_audio_acoustic_hidden_states_packed=silence,
                    refer_audio_order_mask=torch.zeros((1,), dtype=torch.long, device="cuda"),
                    src_latents=silence,
                    chunk_masks=torch.ones((1, 750, 64), dtype=torch.bfloat16, device="cuda"),
                    is_covers=torch.zeros((1,), dtype=torch.long, device="cuda"),
                    silence_latent=silence,
                    seed=seed,
                    infer_method="ode",
                    shift=3.0,
                    precomputed_lm_hints_25Hz=silence,
                )
    for handle in handles:
        handle.remove()
    missing = sorted(names - {n for n, v in amax.items() if v > 0})
    if missing:
        raise RuntimeError(f"{len(missing)} projections saw no input (first: {missing[:3]})")
    scales = {name: amax[name] / FP8_E4M3_MAX for name in sorted(names)}
    return outlier_filtered(scales) if filter_outliers else scales


def outlier_filtered(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its kind with ``None``."""
    import statistics

    medians = {
        stem: statistics.median(v for n, v in scales.items() if _kind(n) == stem)
        for stem in PROJECTIONS
    }
    return {
        name: None if value > OUTLIER_RATIO * medians[_kind(name)] else value
        for name, value in scales.items()
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("checkpoint", type=Path, help="ACE-Music/Ace-Step1.5 snapshot directory")
    parser.add_argument("--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args(argv)
    scales = calibrate(args.checkpoint)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[MODEL_KEY] = scales
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
