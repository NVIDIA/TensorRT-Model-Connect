# CogView3-Plus image generation

Supports `zai-org/CogView3-Plus-3B` through `text_to_image` at 512×512 pixels. The family owns T5 conditioning (224 tokens), the resolution-conditioned image transformer, deterministic velocity DDIM sampling, and VAE RGB decoding. All three components execute as FP32 TensorRT engines with native orchestration.

Prompts are ASCII text without tokenizer control tokens. Classifier-free guidance uses the official default zero unconditional embeddings. Config fields are `num_steps` (1–1000, default 50), `guidance_scale` (default 5), and `seed` (default zero). Optional replay supplies unscaled initial Gaussian noise in float32 NCHW [1,16,64,64]; empty replay uses portable SplitMix64/Box–Muller initialization. Other resolutions, batching, parallelism, quantization, and cache budgets are rejected.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/cogview3_plus/tests --e2e-model cogview3_plus -q`, setting `TRTMC_COGVIEW3_PLUS_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY`. The complete guided and unguided cases compare every pixel against the official Diffusers pipeline with identical initial noise. Required gates are maximum absolute error 0.002, mean absolute error 0.001, and PSNR at least 45 dB.
