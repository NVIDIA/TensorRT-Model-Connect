# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the Allegro transformer.

Runs the Diffusers pipeline (BF16 transformer, FP32 T5 encoder) over fixed calibration
prompts and seeds at the default 88 frames and 720x1280, records ``max(abs(input))`` of every
linear layer of the transformer blocks over all denoising steps (both classifier-free
guidance passes), and writes ``amax / 448`` per recipe projection into
``fp8_activation_scales.json`` with the checkpoint identity. A projection whose input is above
``OUTLIER_RATIO`` times the median of its kind is written as ``null`` (stays BF16). Users
never run this; only a new checkpoint needs it.

    python -m families.allegro.calibrate_fp8_scales CHECKPOINT_DIR
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from families.allegro.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    OUTLIER_RATIO,
    SCALE_KEY,
    checkpoint_identity,
    kind,
    projections,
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
    "A vintage train crosses a stone bridge in a green valley, steam rising.",
    "An old fisherman repairs a net on a wooden dock, harbor in the background.",
    "Colorful paint drops fall into water and swirl, high-speed footage.",
    "A skateboarder rolls down an empty city street lined with palm trees.",
)
FRAMES, HEIGHT, WIDTH = 88, 720, 1280
STEPS = 32
GUIDANCE = 7.5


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


def calibrate(root: Path, prompts=PROMPTS, seed_offset: int = 0) -> tuple[list[float], dict]:
    """Run the pipeline; return the checkpoint identity and ``max(abs(input))`` per linear."""
    import numpy as np
    import torch
    from diffusers import AllegroPipeline
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import T5EncoderModel

    encoder = T5EncoderModel.from_pretrained(root / "text_encoder", torch_dtype=torch.float32)
    pipe = AllegroPipeline.from_pretrained(
        root, text_encoder=encoder, torch_dtype=torch.bfloat16
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    encode_prompt = pipe.encode_prompt

    def encode_bf16(*args, **kwargs):
        positive, mask, negative, negative_mask = encode_prompt(*args, **kwargs)
        negative = None if negative is None else negative.to(torch.bfloat16)
        return positive.to(torch.bfloat16), mask, negative, negative_mask

    forward = pipe.transformer.forward

    def sequential_guidance(**kwargs):
        # Evaluate the two guidance branches one at a time to bound attention memory.
        fields = ("hidden_states", "encoder_hidden_states", "encoder_attention_mask", "timestep")
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            outputs = [
                forward(**{**kwargs, **{k: kwargs[k][i : i + 1] for k in fields}})[0]
                for i in range(kwargs["hidden_states"].shape[0])
            ]
        return (torch.cat(outputs),)

    pipe.encode_prompt = encode_bf16
    pipe.transformer.forward = sequential_guidance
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
    shape = (1, 4, FRAMES // 4, HEIGHT // 8, WIDTH // 8)
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            seed = 1000 + seed_offset + index
            noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
            pipe(
                prompt=prompt,
                height=HEIGHT,
                width=WIDTH,
                num_frames=FRAMES,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                latents=torch.from_numpy(noise).to("cuda", torch.bfloat16),
                generator=torch.Generator("cuda").manual_seed(seed),
                clean_caption=False,
                output_type="latent",
            )
    for handle in handles:
        handle.remove()
    from safetensors import safe_open

    identity = None
    for path in sorted((root / "transformer").glob("*.safetensors")):
        with safe_open(path, framework="numpy") as shard:
            if IDENTITY_TENSOR in shard.keys():
                identity = checkpoint_identity(shard.get_tensor(IDENTITY_TENSOR).astype("float32"))
    if identity is None:
        raise RuntimeError(f"the Allegro transformer has no {IDENTITY_TENSOR}")
    return identity, {name: float(value) for name, value in amax.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    identity, amax = calibrate(args.checkpoint)
    scales = scales_from_amax(amax, projections())
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[SCALE_KEY] = {"identity": identity, "scales": scales}
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(SCALE_KEY, sum(v is None for v in scales.values()), "outliers of", len(scales))


if __name__ == "__main__":
    main()
