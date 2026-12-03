# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent Diffusers components with the complete pipeline dependencies."""

from pathlib import Path
import json
import sys


def _reference(directory, pixels, gaussian, case, guidance):
    """Official components and scheduler, with identical sampled input operands."""
    import numpy as np
    import torch
    from diffusers import Cosmos2VideoToWorldPipeline

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = Cosmos2VideoToWorldPipeline.from_pretrained(
        directory, torch_dtype=torch.float32, local_files_only=True
    ).to("cuda", torch.float32)
    pipe.text_encoder.set_attn_implementation("eager")
    context, negative = pipe.encode_prompt(
        prompt=case["prompt"],
        negative_prompt="",
        do_classifier_free_guidance=guidance > 1,
        max_sequence_length=64,
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    video = (
        torch.from_numpy(np.asarray(pixels, dtype=np.float32) / 255)
        .permute(2, 0, 1)[None, :, None]
        .to("cuda")
    )
    video = (video * 2 - 1).repeat(1, 1, 5, 1, 1)
    noise = torch.from_numpy(gaussian.copy()).to("cuda").reshape(2, 1, 16, 2, 16, 16)
    with torch.no_grad():
        posterior = pipe.vae.encode(video).latent_dist
        means = torch.tensor(pipe.vae.config.latents_mean, device="cuda")[None, :, None, None, None]
        stds = torch.tensor(pipe.vae.config.latents_std, device="cuda")[None, :, None, None, None]
        conditioning = (
            (posterior.mean + posterior.std * noise[0] - means)
            / stds
            * pipe.scheduler.config.sigma_data
        )
        latents = noise[1] * pipe.scheduler.config.sigma_max
        indicator = torch.zeros(1, 1, 2, 1, 1, device="cuda")
        indicator[:, :, 0] = 1
        mask = indicator.expand(1, 1, 2, 16, 16).contiguous()
        padding = torch.zeros(1, 1, 128, 128, device="cuda")
        pipe.scheduler.set_timesteps(
            sigmas=torch.linspace(0, 1, case["num_steps"], dtype=torch.float64), device="cuda"
        )
        pipe.scheduler.sigmas[-1] = pipe.scheduler.sigmas[-2]
        for i, timestep in enumerate(pipe.scheduler.timesteps):
            sigma = pipe.scheduler.sigmas[i].to("cuda")
            t = sigma / (sigma + 1)
            hidden = indicator * conditioning + (1 - indicator) * latents * (1 - t)
            time = indicator * (0.0001 / 1.0001) + (1 - indicator) * t

            def prediction(embeds):
                value = pipe.transformer(
                    hidden_states=hidden,
                    timestep=time,
                    encoder_hidden_states=embeds,
                    condition_mask=mask,
                    padding_mask=padding,
                    fps=16,
                    return_dict=False,
                )[0]
                denoised = (1 - t) * latents - t * value
                return indicator * conditioning + (1 - indicator) * denoised

            denoised = prediction(context)
            if guidance > 1:
                denoised = denoised + guidance * (denoised - prediction(negative))
            derivative = (latents - denoised) / sigma
            latents = pipe.scheduler.step(derivative, timestep, latents, return_dict=False)[0]
        decoded = pipe.vae.decode(
            latents * stds / pipe.scheduler.config.sigma_data + means, return_dict=False
        )[0]
    return (decoded[0].permute(1, 2, 3, 0).float().cpu().numpy() * 0.5 + 0.5).clip(0, 1)


if __name__ == "__main__":
    import numpy as np

    with np.load(sys.argv[2], allow_pickle=False) as operands:
        result = _reference(
            Path(sys.argv[1]),
            operands["pixels"],
            operands["gaussian"],
            json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")),
            float(sys.argv[4]),
        )
    np.save(sys.argv[5], result, allow_pickle=False)
