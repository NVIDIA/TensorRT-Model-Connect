# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invoke Diffusers with the same seeded Gaussian stream as the native request."""

import math


def _gaussian_stream(seed):
    modulus = 2**64

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) % modulus
        bits = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) % modulus
        bits = ((bits ^ (bits >> 27)) * 0x94D049BB133111EB) % modulus
        bits ^= bits >> 31
        return ((bits >> 12) + 0.5) / 2**52

    while True:
        radius = math.sqrt(-2 * math.log(uniform()))
        phase = math.tau * uniform()
        yield radius * math.cos(phase)
        yield radius * math.sin(phase)


def generate_reference(model_dir, prior_dir, manifest, case, monkeypatch):
    from itertools import islice

    import torch
    from diffusers import KandinskyPipeline, KandinskyPriorPipeline
    from diffusers.pipelines.kandinsky import pipeline_kandinsky, pipeline_kandinsky_prior
    from diffusers.schedulers import scheduling_unclip

    stream = _gaussian_stream(case["seed"])

    def normal(shape, *, dtype=None, device=None, **_):
        samples = list(islice(stream, math.prod(shape)))
        return torch.tensor(samples, device=device, dtype=dtype).reshape(shape)

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    for module in (pipeline_kandinsky_prior, pipeline_kandinsky, scheduling_unclip):
        monkeypatch.setattr(module, "randn_tensor", normal)

    options = {"local_files_only": True, "use_safetensors": True, "torch_dtype": torch.float32}
    prior = KandinskyPriorPipeline.from_pretrained(prior_dir, **options).to("cuda")
    prior.set_progress_bar_config(disable=True)
    embeds = prior(case["prompt"], negative_prompt=case.get("negative_prompt"))
    del prior
    torch.cuda.empty_cache()

    # PyTorch's cuDNN convolution path can retain substantial temporary memory
    # on a shared GPU. The eager FP32 convolution is the same oracle operation.
    with torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
        decoder = KandinskyPipeline.from_pretrained(model_dir, **options).to("cuda")
        decoder.set_progress_bar_config(disable=True)
        result = decoder(
            case["prompt"],
            image_embeds=embeds.image_embeds,
            negative_image_embeds=embeds.negative_image_embeds,
            num_inference_steps=case["num_inference_steps"],
            guidance_scale=case["guidance_scale"],
            height=manifest["image_height"],
            width=manifest["image_width"],
            output_type="np",
        ).images[0]
    return result
