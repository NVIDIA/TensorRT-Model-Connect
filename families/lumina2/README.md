# Lumina-Image 2.0

The `lumina2` family builds the Gemma 2 text encoder, NextDiT denoiser, and
AutoencoderKL decoder as strongly typed FP32 TensorRT engines from
[unsloth/Lumina-Image-2.0](https://huggingface.co/unsloth/Lumina-Image-2.0).
The native runtime implements `text_to_image` for one RGB image on one GPU.

The build fixes the image dimensions and maximum text length. Each image
side must be a multiple of 16 up to 1024, with 1024 × 1024 and 256 tokens
as defaults. Inference supports `negative_prompt`, `num_steps`,
`guidance_scale`, `cfg_trunc_ratio`, and `seed`. User-provided initial latents
have shape `[1, 16, height / 8, width / 8]` and use FP32.
