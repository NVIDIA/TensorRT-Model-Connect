# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Diffusers output for an identical replay input."""

LATENT_SHAPE = (1, 4, 128, 128)


def generate(root, case, noise, output):
    import torch
    from diffusers import AutoencoderKL, LuminaPipeline
    from safetensors import safe_open

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_conv_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        vae_dir = root / "vae"
        vae = AutoencoderKL.from_pretrained(
            vae_dir, local_files_only=True, torch_dtype=torch.float32
        )
        with safe_open(vae_dir / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
            original = weights.get_tensor("decoder.conv_out.weight")
            assert torch.equal(vae.decoder.conv_out.weight.detach(), original)
        pipe = LuminaPipeline.from_pretrained(
            root, vae=vae, local_files_only=True, torch_dtype=torch.bfloat16
        )
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        initial = torch.from_numpy(noise).to(device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            latents = pipe(
                prompt=case["prompt"],
                negative_prompt=case["negative_prompt"],
                height=1024,
                width=1024,
                num_inference_steps=case["num_inference_steps"],
                guidance_scale=case["guidance_scale"],
                latents=initial,
                clean_caption=False,
                output_type="latent",
            ).images
            scaled = (latents / pipe.vae.config.scaling_factor).float()
            # Keep the reference's 1024-pixel decode inside a shared GPU slot.
            # cuDNN can reserve a large transient workspace for these convolutions.
            with torch.backends.cudnn.flags(enabled=False):
                pixels = pipe.vae.decode(scaled, return_dict=False)[0]
            if not torch.isfinite(pixels).all().item():
                raise ValueError("Diffusers returned nonfinite image pixels")
            pipe.image_processor.postprocess(pixels, output_type="pil")[0].save(output)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_conv_tf32
