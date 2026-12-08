# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Diffusers reference with matched stochastic inputs."""

import numpy as np

LATENT_SHAPE = (1, 4, 128, 128)


def noise(rng: np.random.RandomState) -> np.ndarray:
    values = (
        rng.randint(0, 2**32, size=(np.prod(LATENT_SHAPE) // 2, 2), dtype=np.uint32) + 0.5
    ) / 2**32
    radius = np.sqrt(-2 * np.log(values[:, 0]))
    angle = 2 * np.pi * values[:, 1]
    return (
        np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
        .reshape(LATENT_SHAPE)
        .astype(np.float32)
    )


def generate(model_dir, case, initial, output, monkeypatch):
    import torch
    from diffusers import HunyuanDiTPipeline
    from diffusers.schedulers import scheduling_ddpm

    rng = np.random.RandomState(case["seed"] ^ 0x9E3779B9)

    def replay_noise(shape, *, generator=None, device=None, dtype=None):
        assert tuple(shape) == LATENT_SHAPE
        assert generator is None
        return torch.from_numpy(noise(rng)).to(device=device, dtype=dtype)

    pipe = HunyuanDiTPipeline.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        safety_checker=None,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    with torch.inference_mode(), monkeypatch.context() as patch:
        patch.setattr(scheduling_ddpm, "randn_tensor", replay_noise)
        result = pipe(
            prompt=case["prompt"],
            negative_prompt=case["negative_prompt"],
            guidance_scale=case["guidance_scale"],
            num_inference_steps=case["num_inference_steps"],
            latents=torch.from_numpy(initial).to(device="cuda", dtype=torch.bfloat16),
            height=1024,
            width=1024,
            use_resolution_binning=False,
        )
    result.images[0].save(output)
