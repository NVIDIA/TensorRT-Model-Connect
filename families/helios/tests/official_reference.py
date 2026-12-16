# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the pinned Diffusers pipeline using a replay of the SDK's noise draws."""

from unittest.mock import patch

import numpy as np


class Replay:
    def __init__(self, seed):
        self.random = np.random.RandomState(seed)

    def uniform(self, shape):
        integers = self.random.randint(0, 2**32, size=shape, dtype=np.uint32)
        return (integers.astype(np.float64) + 0.5) / 2**32

    def normal(self, shape):
        count = int(np.prod(shape))
        uniforms = self.uniform(((count + 1) // 2, 2))
        radius = np.sqrt(-2.0 * np.log(uniforms[:, 0]))
        theta = 2 * np.pi * uniforms[:, 1]
        samples = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
        return samples.reshape(-1)[:count].astype(np.float32).reshape(shape)


def generate(checkpoint, frames, case, text_length):
    import torch
    from diffusers import AutoencoderKLWan, HeliosPipeline

    vae = AutoencoderKLWan.from_pretrained(
        checkpoint / "vae", torch_dtype=torch.float32, local_files_only=True
    )
    pipeline = HeliosPipeline.from_pretrained(
        checkpoint, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    return run_pipe(pipeline, frames, case, text_length)


def run_pipe(pipeline, frames, case, text_length):
    import torch
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from diffusers.pipelines.helios import pipeline_helios

    height, width = frames[0].height, frames[0].width
    frame_shape = (1, 16, 1, height // 8, width // 8)
    clip_shape = (1, 16, 9, height // 8, width // 8)
    draws = iter(
        [
            ("normal", frame_shape),
            ("normal", clip_shape),
            ("uniform", (1,)),
            ("normal", frame_shape),
            ("uniform", (9,)),
            ("normal", clip_shape),
            ("normal", clip_shape),
        ]
    )
    replay = Replay(case["seed"])

    def draw(kind, shape, device, dtype):
        shape = tuple(shape)
        assert (kind, shape) == next(draws), "The reference changed its noise sequence"
        values = getattr(replay, kind)(shape)
        return torch.tensor(values, device=device, dtype=dtype or torch.float32)

    def sample(posterior, generator=None):  # noqa: ARG001
        return posterior.mean + posterior.std * draw(
            "normal", posterior.mean.shape, posterior.mean.device, posterior.mean.dtype
        )

    def uniform(*shape, device=None, dtype=None, generator=None):  # noqa: ARG001
        return draw("uniform", shape, device, dtype)

    def normal(shape, generator=None, device=None, dtype=None, layout=None):  # noqa: ARG001
        return draw("normal", shape, device, dtype)

    with (
        patch.object(DiagonalGaussianDistribution, "sample", sample),
        patch.object(pipeline_helios, "randn_tensor", normal),
        patch.object(pipeline_helios.torch, "rand", uniform),
    ):
        future = pipeline(
            prompt=case["prompt"],
            video=frames,
            width=width,
            height=height,
            num_frames=33,
            num_inference_steps=case["num_steps"],
            guidance_scale=case["guidance_scale"],
            max_sequence_length=text_length,
            output_type="np",
        ).frames[0]
    assert next(draws, None) is None
    return future
