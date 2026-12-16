# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the pinned distilled pipeline with the exact same initial latent tensor."""

import json
import sys
from pathlib import Path

import torch
from diffusers import Krea2Pipeline


def main():
    checkpoint, case_json, output = (Path(item) for item in sys.argv[1:])
    case = json.loads(case_json.read_text(encoding="utf-8"))
    pipe = Krea2Pipeline.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
    )
    pipe.enable_model_cpu_offload()
    noise = torch.randn(
        1, 16, case["height"] // 8, case["width"] // 8, dtype=torch.bfloat16,
        generator=torch.Generator(device="cpu").manual_seed(case["seed"]),
    )
    noise.float().numpy().tofile(output / "initial.f32")
    packed = pipe._pack_latents(noise, *noise.shape)
    with torch.inference_mode():
        result = pipe(
            case["prompt"], height=case["height"], width=case["width"],
            num_inference_steps=case["num_steps"], guidance_scale=0.0, latents=packed,
        )
    result.images[0].save(output / "reference.png")


if __name__ == "__main__":
    main()
