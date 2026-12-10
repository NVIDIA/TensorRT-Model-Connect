# HunyuanImage 2.1

This family builds [HunyuanImage-2.1-Diffusers](https://huggingface.co/hunyuanvideo-community/HunyuanImage-2.1-Diffusers)
for the `text_to_image` Task with TensorRT. It uses BF16 for the Qwen language encoder, transformer,
and VAE and FP32 for the Glyph ByT5 encoder.

The default bundle generates one 2048×2048 image. Each bundle fixes the image geometry and text
capacity at build time. Image sides must be multiples of 64, with at most 4096 latent tokens.
`max_sequence_length` sets the Qwen text capacity, from 2 to 1000. Text inside straight or curly
quotation marks goes through the glyph encoder. Sampling accepts `seed`, `num_steps`,
`negative_prompt`, and `guidance_scale`. Request-specific latent input uses contiguous CHW FP32.
