# LTX-Video

This family builds Lightricks LTX-Video (`Lightricks/LTX-Video` in the manifests,
a 2B diffusion transformer with 28 blocks and hidden size 2048) for
the `text_to_video` Task. The original `image_generation` build selector and
bundles remain supported. A bundle holds the T5
text encoder, the DiT denoiser and the VAE decoder. With classifier-free
guidance the denoiser runs twice per step.

## Public Task

Send a UTF-8 prompt of up to 1 MiB and optionally the packed initial latent
values. Within this transport limit, the tokenizer retains its original T5
sequence truncation. The clip
contains every generated RGB frame as contiguous normalized Float32 pixels in
frame, height, width and channel order. The frame times start at zero and use
the frame rate saved in the bundle. There is no conditioned prefix.

The frame count, width and height are fixed at build time. A one-frame bundle
also implements `text_to_image` and returns the same pixels. Multi-frame bundles
implement the video Task. The two checked-in profiles produce nine 256×256
frames. The native scheduler accepts a step count and guidance scale. It uses
the bundle defaults for nonpositive steps and a negative scale. A request may select up to 1000
denoising steps. With guidance above 1, the Task uses an explicit
`negative_prompt` or the bundle's saved negative prompt when omitted. With
guidance at or below 1, only the positive prediction contributes. Each text
input is limited to 1 MiB. Explicit packed Float32 latents take
precedence over the seed. Otherwise the native generator uses its seeded normal
distribution, with negative seeds selecting zero.

## Quantization

`quantization=fp8` (fp16 precision) quantizes the original checkpoint at build
time. The two feed-forward linears of every block (`ff.net.0.proj` and
`ff.net.2`, 56 projections) run as FP8 GEMMs: per-tensor weight scale
amax / 448, static activation scales from `fp8_activation_scales.json`, fp16
Dequantize. Attention, modulation, embeddings, the T5 encoder and the VAE stay
fp16. On B300 (TensorRT 11.1 and 11.4) one DiT call is 1.14x to 1.17x faster
than fp16 at 480x704 with 25 to 161 frames (1.05x at 256x256x9), and the
denoiser plan is 0.87 GiB smaller.

### NVFP4

NVFP4 for the feed-forward was measured in the investigation before the FP8
change and is not shipped. Only the quality result of that investigation was
recorded. No NVFP4 code is in the family; `quantization=nvfp4` is refused.

| Item | NVFP4 feed-forward | FP8 feed-forward (shipped) |
|---|---|---|
| Speed vs FP8 and fp16 | not recorded | 1.14x to 1.17x vs fp16 per DiT call (480x704) |
| Quality: LPIPS against the fp16 engine (lower is better) | 0.16 to 0.27 | 0.031 to 0.059 (mean per prompt set and size) |
| Non-finite outputs | not recorded | 0 in 3,360 DiT calls |
| GPU, TensorRT | not recorded | B300, TensorRT 11.1 and 11.4 |

The NVFP4 and FP8 values come from different runs (prompts and calibration
differ), so compare them only roughly.

Reason: the quality loss. With NVFP4 the videos move too far from the fp16
engine (LPIPS 0.16 to 0.27), while the shipped FP8 build is already at 0.031
to 0.059 with a tail of single prompts at 0.11 to 0.22.
