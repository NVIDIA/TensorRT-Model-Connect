# HunyuanDiT Distilled

This family implements the [Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled) checkpoint for the `text_to_image` Task. The TensorRT bundle targets one 1024×1024 RGB image per request in BF16 on one device. The checkpoint retains its upstream license.

The family builds the BERT and multilingual T5 prompt encoders, DiT velocity predictor, and VAE decoder. Generation uses the checkpoint's 25-step DDPM profile by default. The optional initial-latent replay is a contiguous float32 `[1, 4, 128, 128]` tensor. Both ordinary and replay generation use the configured seed for stochastic DDPM steps.

The native WordPiece tokenizer uses ICU for Unicode normalization. Each UTF-8 prompt is limited to 64 KiB before tokenization.

## FP8 quantization

`--quantization fp8` (BF16 build, one GPU) self-quantizes the DiT denoiser at build time
(`quantization.py`). No FP8 or NVFP4 checkpoint and no official quantization config exist
for HunyuanDiT, so the recipe follows the public DiT guidelines and per-block measurements.
FP8 weights are never stored. The default stays `--quantization none`.

| Item | Value |
|---|---|
| Quantized (W8A8, per-tensor scales) | `attn1.to_q`, `attn1.to_k`, `attn1.to_v`, `attn2.to_q`, `ff.net.0.proj`, `ff.net.2` of DiT blocks 2 to 37 (216 linears) |
| Kept BF16 | blocks 0, 1, 38, 39; attention output projections (TensorRT 11.5 cannot build an FP8 Quantize after the fused attention: the FP8 type reaches the softmax); cross-attention `to_k` / `to_v` (333 text tokens); `skip_linear`; AdaLN, embedders, `proj_out`; BERT and T5 encoders; VAE |
| Graph | `input -> Quantize -> Dequantize(bf16) -> MatMul`, weight `FP8 constant -> Dequantize(bf16)`, bias added in BF16 |
| Weight scale | `amax / 448` of the checkpoint weight, computed at build time |
| Activation scale | static, `max(abs(input)) / 448` (the ModelOpt `FP8_DEFAULT_CFG` max statistic) over 32 prompts x 25 steps x both guidance branches at 1024x1024 (`calibrate_fp8_scales.py`); stored in `fp8_activation_scales.json`, keyed by the model config and the first values of `pos_embed.proj.bias` |
| Checks | an already-quantized checkpoint, another checkpoint, a missing or non-positive scale and other formats are refused |

Why blocks 0, 1, 38 and 39 stay BF16: PyTorch FP8 fake quantization of the feed-forward
of block 0 alone gave as much velocity error as all other blocks together. Without the edge
blocks the velocity error per DiT call drops from 0.158 to 0.082 (BF16 engine: 0.068).

Results, TensorRT 11.5.0.63, 1024x1024, 25 steps, guidance 5, batched guidance (DiT batch 2):

| | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| DiT call, ms | 44.56 | 38.34 (1.16x) | 41.13 | 35.47 (1.16x) |
| Request, ms | 1222 | 1099 (1.11x) | 1151 | 1033 (1.11x) |
| DiT plan, GiB | 2.84 | 2.00 | 2.84 | 2.00 |
| LPIPS vs PyTorch, mean (max) | 0.210 (0.324) | 0.212 (0.380) | 0.209 (0.333) | 0.212 (0.348) |
| PSNR vs PyTorch, mean (min), dB | 22.12 (18.64) | 22.07 (16.97) | 22.00 (18.61) | 22.19 (17.39) |
| Velocity error per DiT call | 0.068 | 0.082 | 0.068 | 0.082 |
| E2E PSNR vs Diffusers, dB | 22.26 | 22.50 | 22.29 | 22.92 |

- DiT call: median of 80 calls (8 interleaved rounds of 10). Request: encoders and VAE
  timed per engine, plus 25 native steps from the `trtmc generate-image` wall time at 200
  and 1 steps.
- Quality: 8 held-out prompts (English and Chinese) with matched initial latents and DDPM
  noise, Diffusers pipeline with the TensorRT DiT, against the PyTorch BF16 DiT. The
  stochastic 25-step sampler amplifies small differences, so the BF16 engine itself is at
  LPIPS 0.21; FP8 stays at that floor. Velocity error: relative L2 of one DiT call against
  the PyTorch DiT on 20 captured real inputs.
- No non-finite output (200 DiT calls per GPU). The plan has 144 GEMM kernels with FP8
  inputs (one fused q/k/v, cross `to_q`, `ff.net.0.proj` and `ff.net.2` per block).
- Larger sets measured on B200 (DiT speed, LPIPS / PSNR vs PyTorch): feed-forward in all
  blocks 1.12x, 0.256 / 21.4 dB; feed-forward and q/k/v in all blocks 1.18x, 0.313 /
  20.0 dB; plus `skip_linear` without the edge blocks 1.17x, 0.221 / 21.9 dB.

The premerge case `hunyuandit-distilled-1024-fp8` checks the native FP8 bundle against
Diffusers (PSNR >= 20 dB, measured 22.50 dB on B200 and 22.92 dB on B300). FP8 builds with all activation scales x0.1
and x0.3 fail it (9.63 and 12.24 dB).
