# GLM-Image Model Family

Self-contained TensorRT-Model-Connect family for [zai-org/GLM-Image](https://huggingface.co/zai-org/GLM-Image) (`GlmImagePipeline`), implementing the `text_to_image` semantic Task (`trtmc::TextToImage`).

## Architecture

A GLM-Image `text_to_image` bundle packs four TensorRT engines alongside the host AR token embedding table and GLM BPE tokenizer:

1. **`ar_decoder.plan`** (`GlmImageForConditionalGeneration` text decoder): unified prefill + decode engine (40 layers, GQA 32/2, head dim 128, partial split-half 3D M-RoPE, 4 RMSNorms/layer, SwiGLU, `lm_head` over 16,512 vision tokens) that generates preview and target visual prior tokens, upsampled 2x nearest-neighbor for the denoiser.
2. **`text_encoder.plan`** (ByT5 `T5EncoderModel`, FP32): encodes quoted glyph spans extracted from the prompt (`'...'`, `“...”`, `"..."`, `「...」`, or `""` when unquoted) with bidirectional relative attention bias.
3. **`denoiser.plan`** (`GlmImageTransformer2DModel`): 30-layer DiT with 12-way AdaLN-Zero, QK LayerNorm, 2D split-half RoPE on the image stream, prior codebook embedding with CFG drop-before-projector, and `FlowMatchEulerDiscreteScheduler` (linear dynamic time shift).
4. **`vae_decoder.plan`** (`AutoencoderKL` decoder, FP32): unnormalizes 16-channel latents with `latents_std`/`latents_mean` and decodes RGB pixels.

## Runtime Config Fields

- `seed` (`int64`, default `0`): seed for AR sampling and Gaussian initial latents.
- `num_steps` (`int64`, default `50`): FlowMatch Euler denoising steps in `[1, num_train_timesteps - 1]`.
- `cfg_scale` (`float64`, default `1.5`): classifier-free guidance scale (active when `> 1.0`).
- `height`, `width` (`int64`): fixed output dimensions of the built bundle.
- `ar_do_sample` (`bool`, default `true`), `ar_temperature` (`float64`, default `0.9`), `ar_top_p` (`float64`, default `0.75`), `ar_top_k` (`int64`, default `16512`): AR prior-token decoding controls.

## Quantization

`quantization=fp8` (with `precision=bf16`) quantizes the BF16 checkpoint of the
DiT denoiser at build time. In every one of the 30 blocks, `attn1.to_q`,
`attn1.to_k`, `attn1.to_v`, `ff.net.0.proj` and `ff.net.2` run as FP8 GEMMs: FP8
weights with a per-tensor scale (amax / 448) and static per-tensor activation
scales from `fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (max of `abs(input)` over 16 prompts, 50 steps, both
guidance branches). The feed-forward weights are shared by the image and glyph
streams. The AR prior-token model, the glyph encoder, the VAE, the attention
output projections, AdaLN, the input/condition projections and the output layer
stay BF16. The default stays `quantization=none`.

Measured on TensorRT 11.5, 1024x1024, 50 steps, `cfg_scale` 1.5, greedy AR.
Quality is FP8 vs the BF16 bundle on the same GPU, 8 held-out prompts (not used
in calibration); two BF16 builds are bit-identical, so the noise floor is 0.

| Item | B200 | B300 |
|---|---|---|
| Denoiser call, BF16 / FP8 | 59.5 / 41.3 ms (1.44x) | 56.1 / 39.0 ms (1.44x) |
| Denoise (50 steps), BF16 / FP8 | 6.04 / 4.26 s | 5.64 / 4.00 s |
| Request, BF16 / FP8 | 15.4 / 13.6 s (1.13x) | 15.1 / 13.4 s (1.12x) |
| PSNR mean (min) | 39.6 (33.7) dB | 39.6 (33.1) dB |
| SSIM mean | 0.993 | 0.993 |
| LPIPS mean (max) | 0.0046 (0.011) | 0.0046 (0.011) |
| Non-finite outputs | 0 | 0 |
| Bundle size | 35.3 -> 26.5 GB | same |

The request gain is small because the AR model takes about 57% of the request
and stays BF16.

### Not quantized

- AR decoder (FP8 q/k/v, gate/up and down GEMMs, down of layers 0 and 2 kept
  BF16 for their 50x activation outliers): decode is 1.14x to 1.17x faster, but
  teacher-forced KL vs BF16 is 0.50 and top-1 agreement is 0.68. The generated
  prior tokens then differ from BF16 and the images change (PSNR 12 dB, LPIPS
  0.5 vs BF16). Not shipped.
- Attention output projections (`attn1.to_out.0` in the DiT, `o_proj` in the
  AR model): an FP8 Quantize right after the fused attention fails to build on
  TensorRT 11.5.

### NVFP4

NVFP4 was measured and is not shipped. NVFP4 weights and activations (block 16,
FP8 block scales, dynamic activation quantization) on the feed-forward GEMMs of
all 30 blocks, the other projections FP8, B200, same 8 held-out prompts:

| Variant | Denoise (50 steps) | vs FP8 | PSNR vs BF16 | LPIPS vs BF16 | LPIPS vs FP8 LPIPS |
|---|---|---|---|---|---|
| FP8 (shipped) | 4.26 s | 1.00x | 39.6 dB | 0.0046 | 1.0x |
| `ff.net.0.proj` NVFP4 | 4.15 s | 1.03x | 34.2 dB | 0.0128 | 2.8x |
| `ff.net.0.proj` + `ff.net.2` NVFP4 | 3.87 s | 1.10x | 30.3 dB | 0.0359 | 7.8x |

Both variants are fast enough but lose more than about 2x the FP8 quality.

## Licensing

See `NOTICE` and `UNICODE_LICENSE.txt` in this directory for third-party notices.
