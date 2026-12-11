# Allegro

Allegro generates video from an English text prompt using the `text_to_video`
Task. The bundle contains a TensorRT T5 encoder, the Allegro diffusion
transformer and one VAE tile decoder. It uses BF16 denoiser weights and FP32
text encoder and decoder weights. Each bundle fixes the output geometry.
The default is 88 frames at 720×1280. Smaller builds use geometry of
`24 + 16k` frames, 320 or 720 pixels high, and `320 + 240k` pixels wide,
up to the default on each axis.

The runtime supports classifier-free guidance, a negative prompt, seed,
step count and frame rate. It applies Unicode lowercasing and the checkpoint's T5 tokenization. Diffusers comparisons
use `clean_caption=False`. The optional
`initial_latents` input contains unscaled float32 noise in CTHW layout.
Otherwise the seed controls both the initial noise and the Euler ancestral
noise. See [NOTICE](NOTICE) for code provenance.
