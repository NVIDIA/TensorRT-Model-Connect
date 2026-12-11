# PRX

PRX serves [Photoroom/prx-1024-t2i-beta](https://huggingface.co/Photoroom/prx-1024-t2i-beta)
through the `text_to_image` task on one GPU. The family builds a T5Gemma text
encoder, PRX denoiser, and FLUX VAE decoder in TensorRT, with a native
FlowMatch Euler sampling loop.

Build a BF16 or FP32 bundle for one image. The default profile is 1024×1024
and 256 text tokens. Select other fixed dimensions at build time with
positive multiples of 16 and up to 1,048,576 total pixels. The runtime
accepts positive and negative prompts of up to 65,536 UTF-8 bytes each.
It pads or truncates token IDs to the build profile.
It accepts a negative prompt, guidance scale, step count, and seed. To
replay initial noise, provide float32 latents in row-major patch order
`[height / 16, width / 16, 64]` with values ordered by channel, patch row,
and patch column within each patch.
