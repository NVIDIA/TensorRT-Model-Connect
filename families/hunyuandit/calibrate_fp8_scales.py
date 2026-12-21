# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the HunyuanDiT denoiser.

Not used when building an engine. Run it once per checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.hunyuandit.calibrate_fp8_scales --model-dir <diffusers snapshot>

The tool runs the Diffusers ``HunyuanDiTPipeline`` in BF16 at 1024x1024 (25 steps,
guidance 5) over ``PROMPTS`` and records ``max(abs(input))`` of every linear in
the recipe over all steps and both guidance branches (the ModelOpt
``FP8_DEFAULT_CFG`` max statistic). It stores ``amax / 448`` per projection.
A projection whose maximum is above ``OUTLIER_RATIO`` times the median of its
kind is written as ``null`` and stays BF16. It needs a GPU and ``diffusers``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    BLOCKS,
    FP8_E4M3_MAX,
    IDENTITY_TENSOR,
    QUANTIZED_BLOCKS,
    RECIPE,
    checkpoint_identity,
    quantized_names,
    scale_key,
)

OUTLIER_RATIO = 20.0
NEGATIVE_PROMPTS = ("", "blur, noise, low resolution")
# English and Chinese prompts: portraits, scenes, objects and styles.
PROMPTS = (
    "A photo of a cat sitting on a windowsill at sunset",
    "A portrait of an elderly fisherman with a weathered face, soft window light",
    "A busy night market with neon signs and steam rising from food stalls",
    "A red vintage bicycle leaning against a blue wall, shallow depth of field",
    "A watercolor painting of a mountain lake at sunrise with mist over the water",
    "A bakery storefront with fresh bread in the window",
    "A futuristic city skyline at dusk with flying vehicles and glass towers",
    "A close-up photo of a honeybee on a purple lavender flower",
    "A cozy library with tall wooden shelves, a reading lamp and a sleeping dog",
    "An astronaut riding a horse on the surface of Mars, cinematic lighting",
    "一只熊猫在竹林里吃竹子，水墨画风格",
    "A bowl of ramen with soft-boiled eggs, scallions and chili oil, top-down view",
    "A knight in ornate silver armor standing in a misty forest, oil painting style",
    "A children's book illustration of a fox reading under a big oak tree",
    "A minimalist poster of a single black tree on a white background",
    "A rainy city street at night with reflections of car headlights on wet asphalt",
    "A product photo of a ceramic coffee mug with steam on a wooden table",
    "A group of friends laughing around a campfire on a beach at twilight",
    "A detailed pencil sketch of a Victorian house with a wraparound porch",
    "A herd of elephants crossing a river in the African savanna at golden hour",
    "中国古代宫殿，金色屋顶，蓝天白云",
    "A cyberpunk hacker in a dark room lit by several glowing monitors",
    "A hot air balloon festival over rolling green hills, wide angle photo",
    "A tabby kitten sleeping in a basket of knitted wool, warm tones",
    "A medieval castle on a cliff above the sea during a thunderstorm",
    "A farmer's market stall with crates of colorful vegetables",
    "A paper-cut art of a forest with deer, layered in green and gold",
    "A macro photograph of a dewdrop on a spider web at sunrise",
    "An elegant dining table set for two with candles and a vase of white roses",
    "A skateboarder jumping over stairs in an urban plaza, motion blur",
    "一个穿着汉服的女孩站在樱花树下",
    "A snowy mountain village at night with warm lights in the windows",
)


def scales_from_amax(amax: dict[str, float], recipe=RECIPE) -> dict[str, float | None]:
    """``amax / 448`` per recipe projection; ``None`` for outliers of their kind."""
    scales: dict[str, float | None] = {}
    for stem in recipe:
        names = quantized_names(QUANTIZED_BLOCKS, (stem,))
        missing = [name for name in names if not amax.get(name, 0.0) > 0.0]
        if missing:
            raise ValueError(f"calibration recorded no input for {missing[:4]}")
        values = sorted(amax[name] for name in names)
        median = values[len(values) // 2]
        for name in names:
            value = amax[name]
            scales[name] = None if value > OUTLIER_RATIO * median else value / FP8_E4M3_MAX
    return scales


def _record_amax(model_dir: Path, prompts) -> dict[str, float]:
    import numpy as np
    import torch
    from diffusers import HunyuanDiTPipeline

    from .tests.reference import noise

    pipe = HunyuanDiTPipeline.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.bfloat16, safety_checker=None
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    wanted = set(quantized_names())
    amax: dict[str, float] = {}

    def hook(name):
        def record(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].detach().abs().amax()))

        return record

    for name, module in pipe.transformer.named_modules():
        if name in wanted:
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            latents = noise(np.random.RandomState(1000 + index))
            pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPTS[index % len(NEGATIVE_PROMPTS)],
                guidance_scale=5.0,
                num_inference_steps=25,
                latents=torch.from_numpy(latents).to(device="cuda", dtype=torch.bfloat16),
                height=1024,
                width=1024,
                use_resolution_binning=False,
            )
    return amax


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    from safetensors import safe_open

    with safe_open(
        args.model_dir / "transformer" / "diffusion_pytorch_model.safetensors", framework="np"
    ) as reader:
        identity = checkpoint_identity(reader.get_tensor(IDENTITY_TENSOR))
    amax = _record_amax(args.model_dir, PROMPTS[: args.prompts])
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[scale_key(1408, BLOCKS)] = {"identity": identity, "scales": scales_from_amax(amax)}
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
