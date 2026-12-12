# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the family seed stream through the pinned Diffusers pipeline."""

import math
from unittest.mock import patch


def gaussian(seed):
    mask = (1 << 64) - 1

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        value = seed
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        return ((value >> 12) + 0.5) * 2**-52

    while True:
        radius = math.sqrt(-2 * math.log(uniform()))
        angle = 2 * math.pi * uniform()
        yield radius * math.cos(angle)
        yield radius * math.sin(angle)


def generate(directory, prompt, size, case, latents_path):
    import numpy as np
    import torch
    from diffusers import DDPMScheduler, Kandinsky3Pipeline, Kandinsky3UNet, VQModel
    from transformers import T5EncoderModel, T5Tokenizer

    pipeline = Kandinsky3Pipeline(
        tokenizer=T5Tokenizer.from_pretrained(directory / "tokenizer", local_files_only=True),
        text_encoder=T5EncoderModel.from_pretrained(
            directory / "text_encoder",
            variant="fp16",
            use_safetensors=True,
            dtype=torch.float32,
            local_files_only=True,
        ),
        unet=Kandinsky3UNet.from_pretrained(
            directory / "unet",
            variant="fp16",
            use_safetensors=True,
            torch_dtype=torch.float32,
            local_files_only=True,
        ),
        scheduler=DDPMScheduler.from_pretrained(directory / "scheduler", local_files_only=True),
        movq=VQModel.from_pretrained(
            directory / "movq",
            variant="fp16",
            use_safetensors=True,
            torch_dtype=torch.float32,
            local_files_only=True,
        ),
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)

    # The CLI reads the same input file. It does not draw initial noise for
    # explicit latents, so scheduler noise starts at the first seed draw.
    rng = gaussian(case["seed"])

    def replay(shape, generator=None, device=None, dtype=None, layout=None):
        values = np.fromiter(rng, dtype=np.float32, count=math.prod(shape))
        return torch.from_numpy(values.reshape(shape)).to(device=device, dtype=dtype)

    latents = np.fromfile(latents_path, dtype=np.float32).reshape(1, 4, size // 8, size // 8)
    with (
        torch.inference_mode(),
        torch.backends.cudnn.flags(allow_tf32=False),
        patch("diffusers.schedulers.scheduling_ddpm.randn_tensor", replay),
    ):
        image = pipeline(
            prompt=prompt,
            negative_prompt=case.get("negative_prompt"),
            num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"],
            height=size,
            width=size,
            latents=torch.from_numpy(latents).to("cuda"),
            output_type="np",
        ).images[0]
    return np.rint(image * 255).astype(np.uint8)
