# Allegro

Allegro generates video from an English text prompt using the `text_to_video`
Task. The bundle contains a TensorRT T5 encoder, the Allegro diffusion
transformer and one VAE tile decoder. The text encoder runs in FP32, the
denoiser and the VAE decoder in BF16. Each bundle fixes the output geometry.
The default is 88 frames at 720×1280. Smaller builds use geometry of
`24 + 16k` frames, 320 or 720 pixels high, and `320 + 240k` pixels wide,
up to the default on each axis.

The runtime supports classifier-free guidance, a negative prompt, seed,
step count and frame rate. It applies Unicode lowercasing and the checkpoint's T5 tokenization. Diffusers comparisons
use `clean_caption=False`. The optional
`initial_latents` input contains unscaled float32 noise in CTHW layout.
Otherwise the seed controls both the initial noise and the Euler ancestral
noise. See [NOTICE](NOTICE) for code provenance.

## VAE decoder precision

The VAE decoder engine computes in BF16 at TensorRT optimization level 3 (FP32 engine input and
output, FP32 normalization statistics, SiLU and mid-block attention). The default geometry
decodes 75 tiles per video. With TensorRT 11.5 one tile takes 208 ms instead of 734 ms in FP32 on
B200 (202 ms instead of 690 ms on B300), so a 32-step request at 88 frames and 720x1280 takes
179 s instead of 219 s on B200 (176 s instead of 213 s on B300). The videos match the FP32
decoder within LPIPS 0.0004 and PSNR 52.5 dB.
