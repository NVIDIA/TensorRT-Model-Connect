# CogView3-Plus image generation

Supports `zai-org/CogView3-Plus-3B` through `text_to_image` at 512×512 pixels. The family owns T5 conditioning (224 tokens), the resolution-conditioned image transformer, deterministic velocity DDIM sampling, and VAE RGB decoding. All three components execute as TensorRT engines with native orchestration. Builds use bf16 by default: the T5 encoder, the transformer and the VAE run in bf16 while every engine input and output stays FP32, so the runtime is the same for both precisions. `--precision fp32` keeps the FP32 engines (TF32 off).

Prompts are ASCII text without tokenizer control tokens. Classifier-free guidance uses the official default zero unconditional embeddings. Config fields are `num_steps` (1–1000, default 50), `guidance_scale` (default 5), and `seed` (default zero). Optional replay supplies unscaled initial Gaussian noise in float32 NCHW [1,16,64,64]; empty replay uses portable SplitMix64/Box–Muller initialization. Other resolutions, batching, parallelism, quantization, and cache budgets are rejected.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/cogview3_plus/tests --e2e-model cogview3_plus -q`, setting `TRTMC_COGVIEW3_PLUS_MODEL_DIR` to the checkpoint and `TRTMC_RUNTIME_ROOT` to the runtime library directory. Configure with `-DTRTMC_BUILD_TESTS=ON` and build `test_cogview3_plus_sdk_cpp`. Set `TRTMC_NATIVE_BUILD_DIR` if that executable is outside the runtime directory. The complete guided and unguided cases compare every pixel against the official FP32 Diffusers pipeline with identical initial noise. Required gates of the fp32 cases are maximum absolute error 0.002, mean absolute error 0.001, and PSNR at least 45 dB; the bf16 cases carry their own bounds in their manifest.

## Precision

`--precision bf16` (default) and `--precision fp32` build the same three engines. TensorRT 11.5, 512×512, one request with the default 50 steps and guidance 5 (100 denoiser calls); quality on 8 held-out prompts against the Diffusers FP32 pipeline with the same initial noise:

| Build | Request B200 / B300 | Denoiser call B200 / B300 | Engines | LPIPS vs Diffusers FP32 | PSNR |
|---|---|---|---|---|---|
| fp32 | 14769 / 13948 ms | 145.7 / 137.5 ms | 29.6 GiB | 0.0001 | 74.5 dB |
| bf16 (default) | 823 / 770 ms (17.9x / 18.1x) | 8.11 / 7.58 ms | 14.6 GiB | 0.070 (max 0.16) | 26.6 dB |

The bf16 difference comes from 50 guided steps amplifying bf16 rounding; the Diffusers pipeline itself in bf16, the published way to run this checkpoint, is at LPIPS 0.119 (max 0.31) from its FP32 run. No build produced a non-finite pixel. The bf16 E2E cases bound the largest pixel error, the mean pixel error and the PSNR against the FP32 Diffusers reference per case (manifest `cogview3-plus-3b-bf16.json`).
