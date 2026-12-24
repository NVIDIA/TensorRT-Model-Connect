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

## Quantization

`quantization="fp8"` and `quantization="nvfp4"` (with `precision="bf16"`) quantize the BF16
transformer of `rhymes-ai/Allegro` while its engine is built; the text encoder and the VAE keep
their precision. No FP8 or NVFP4 checkpoint and no official quantization config exist for
Allegro.

- `fp8`: W8A8 with per-tensor scales for `attn1.to_q/to_k/to_v`, `attn2.to_q`,
  `ff.net.0.proj` and `ff.net.2` of all 32 blocks (192 projections). The weight scale is
  `amax / 448`; the static input scales in `fp8_activation_scales.json` come from
  `calibrate_fp8_scales.py` (Diffusers BF16, 16 prompts, 88 frames at 720x1280, 32 steps, both
  guidance passes, `max|x| / 448`). The attention output projections stay BF16 (TensorRT 11.5
  does not build an FP8 Quantize after fused attention), and so do the cross-attention key and
  value projections of the text tokens.
- `nvfp4` (Blackwell): the 64 feed-forward projections in NVFP4 (block 16, ModelOpt layout,
  dynamic activation block scales); the other projections of `fp8` stay FP8.

Other checkpoints and already quantized checkpoints raise. Results with TensorRT 11.5 at 88
frames and 720x1280 (transformer call: the engine alone, median; LPIPS (AlexNet) and PSNR of
32-step videos from 6 held-out prompts against the BF16 videos of the same GPU, the same
initial noise):

| GPU | Variant | Transformer engine | Transformer call | LPIPS mean | PSNR mean |
|---|---|---|---|---|---|
| B200 | BF16 | 5.23 GiB | 2216 ms | | |
| B200 | FP8 | 3.34 GiB | 2090 ms | 0.308 | 16.6 dB |
| B200 | NVFP4 | 2.78 GiB | 2061 ms | 0.422 | 13.6 dB |
| B300 | BF16 | 5.23 GiB | 2078 ms | | |
| B300 | FP8 | 3.34 GiB | 1963 ms | 0.305 | 16.5 dB |
| B300 | NVFP4 | 2.78 GiB | 1950 ms | 0.399 | 14.4 dB |

Attention is about 85% of the transformer time at this size, so the quantized GEMMs give a small
speedup. The videos change visibly from small numerical changes: the BF16 bundles on B200 and
B300 already differ by LPIPS 0.19 on the same prompts.
