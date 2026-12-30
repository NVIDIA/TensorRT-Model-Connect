# CogView3-Plus image generation

Supports `zai-org/CogView3-Plus-3B` through `text_to_image` at 512×512 pixels. The family owns T5 conditioning (224 tokens), the resolution-conditioned image transformer, deterministic velocity DDIM sampling, and VAE RGB decoding. All three components execute as TensorRT engines with native orchestration. Builds use bf16 by default: the T5 encoder, the transformer and the VAE run in bf16 while every engine input and output stays FP32, so the runtime is the same for both precisions. `--precision fp32` keeps the FP32 engines (TF32 off).

Prompts are ASCII text without tokenizer control tokens. Classifier-free guidance uses the official default zero unconditional embeddings. Config fields are `num_steps` (1–1000, default 50), `guidance_scale` (default 5), and `seed` (default zero). Optional replay supplies unscaled initial Gaussian noise in float32 NCHW [1,16,64,64]; empty replay uses portable SplitMix64/Box–Muller initialization. Other resolutions, batching, parallelism, and cache budgets are rejected; quantization accepts `none` (default) and `fp8` (see below).

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/cogview3_plus/tests --e2e-model cogview3_plus -q`, setting `TRTMC_COGVIEW3_PLUS_MODEL_DIR` to the checkpoint and `TRTMC_RUNTIME_ROOT` to the runtime library directory. Configure with `-DTRTMC_BUILD_TESTS=ON` and build `test_cogview3_plus_sdk_cpp`. Set `TRTMC_NATIVE_BUILD_DIR` if that executable is outside the runtime directory. The complete guided and unguided cases compare every pixel against the official FP32 Diffusers pipeline with identical initial noise. Required gates of the fp32 cases are maximum absolute error 0.002, mean absolute error 0.001, and PSNR at least 45 dB; the bf16 and FP8 cases carry their own bounds in their manifests.

## Precision

`--precision bf16` (default) and `--precision fp32` build the same three engines. TensorRT 11.5, 512×512, one request with the default 50 steps and guidance 5 (100 denoiser calls); quality on 8 held-out prompts against the Diffusers FP32 pipeline with the same initial noise:

| Build | Request B200 / B300 | Denoiser call B200 / B300 | Engines | LPIPS vs Diffusers FP32 | PSNR |
|---|---|---|---|---|---|
| fp32 | 14769 / 13948 ms | 145.7 / 137.5 ms | 29.6 GiB | 0.0001 | 74.5 dB |
| bf16 (default) | 823 / 770 ms (17.9x / 18.1x) | 8.11 / 7.58 ms | 14.6 GiB | 0.070 (max 0.16) | 26.6 dB |

The bf16 difference comes from 50 guided steps amplifying bf16 rounding; the Diffusers pipeline itself in bf16, the published way to run this checkpoint, is at LPIPS 0.119 (max 0.31) from its FP32 run. No build produced a non-finite pixel. The bf16 E2E cases bound the largest pixel error, the mean pixel error and the PSNR against the FP32 Diffusers reference per case (manifest `cogview3-plus-3b-bf16.json`).

## FP8 quantization

`--quantization fp8` (with the default bf16 precision) runs the main products of the denoiser in FP8. No FP8 checkpoint of CogView3-Plus exists, so the build quantizes the original weights per tensor (`amax / 448`, FP8 weights are never stored) and reads static input scales from `fp8_activation_scales.json`, calibrated with `calibrate_fp8_scales.py` (max over all 50 steps and both guidance branches of 32 prompts at 512×512). FP8 covers `attn1.to_q`, `attn1.to_k`, `attn1.to_v`, `ff.net.0.proj` and `ff.net.2` of all 30 blocks (150 projections). The attention output projection, the adaLN modulation, the embedders, the final layer, the T5 encoder and the VAE stay bf16. The plan runs these products as FP8 GEMMs; the feed-forward input product writes the FP8 input of `ff.net.2` directly.

TensorRT 11.5, same request and prompts as above:

| Build | Request B200 / B300 | Denoiser call B200 / B300 | Denoiser plan | LPIPS vs Diffusers FP32 | LPIPS vs bf16 engine |
|---|---|---|---|---|---|
| bf16 (default) | 836 / 770 ms | 8.24 / 7.58 ms | 5.33 GiB | 0.070 (max 0.16) | 0 |
| fp8 | 631 / 603 ms (1.32x / 1.28x) | 6.19 / 5.92 ms | 3.31 GiB | 0.131 (max 0.25) | 0.111 (max 0.21) |

The FP8 images stay at the distance of the Diffusers bf16 run from FP32 (LPIPS 0.119); no non-finite pixel. Measured and not offered: q/k/v only (1.07x, LPIPS 0.070 vs bf16), feed-forward only (1.25x, 0.122), first and last two blocks in bf16 (1.27x, 0.117); NVFP4 for the feed-forward products with FP8 q/k/v is 1.07x / 1.10x faster than FP8 but its LPIPS against the bf16 engine is 0.253 (2.3x FP8, max 0.40), and NVFP4 for all five products is 0.285, so NVFP4 is not offered. The FP8 E2E cases (manifest `cogview3-plus-3b-fp8.json`) fail when every input scale is multiplied by 0.1 or 0.3.
