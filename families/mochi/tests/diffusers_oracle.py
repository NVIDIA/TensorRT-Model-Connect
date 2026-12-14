# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use independent Diffusers Mochi with a FP32 text encoder and BF16 DiT/VAE."""

from pathlib import Path

import numpy as np


def generate(
    checkpoint: Path,
    *,
    prompt: str,
    negative_prompt: str,
    height: int,
    width: int,
    num_frames: int,
    steps: int,
    guidance: float,
    latents: np.ndarray,
) -> np.ndarray:
    import torch
    from diffusers import MochiPipeline
    from transformers import T5EncoderModel

    old_matmul = torch.get_float32_matmul_precision()
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        encoder = T5EncoderModel.from_pretrained(
            str(checkpoint / "text_encoder"), local_files_only=True, dtype=torch.float32
        ).to("cuda")
        pipeline = MochiPipeline.from_pretrained(
            str(checkpoint),
            variant="bf16",
            text_encoder=encoder,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        with torch.inference_mode():
            # Diffusers derives latent dtype from prompt embeds, which would be
            # FP32 with this encoder unless the BF16 conditioning is supplied.
            text, mask, negative, negative_mask = pipeline.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
                do_classifier_free_guidance=guidance > 1,
            )
            frames = pipeline(
                prompt_embeds=text,
                prompt_attention_mask=mask,
                negative_prompt_embeds=negative,
                negative_prompt_attention_mask=negative_mask,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                latents=torch.from_numpy(latents).to(device="cuda", dtype=torch.bfloat16),
                output_type="np",
            ).frames[0]
        return np.asarray(frames, dtype=np.float32)
    finally:
        torch.set_float32_matmul_precision(old_matmul)
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
