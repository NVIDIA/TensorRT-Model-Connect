# ImageNet64 consistency generation

Supports `openai/diffusers-cd_imagenet64_l2` through `class_id_to_image`. A class ordinal 0–999 selects the published ImageNet vocabulary. The native runtime returns one 64×64 RGB float32 image using the checkpoint's one-step consistency sampler. It owns noise initialization, class validation, a complete UNet engine (fp16 by default, FP32 with `--precision fp32`), scheduler boundary scalings, clipping, and image layout.

An optional `initial_latents` tensor supplies 12,288 float32 values in NCHW [1,3,64,64], interpreted as the unscaled initial Gaussian noise accepted by the official pipeline. Empty replay selects portable SplitMix64/Box–Muller noise from the `seed` config (default zero). The one-step profile has no text input, batching, cache, quantization or multi-step controls.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/consistency_model/tests --e2e-model consistency_model -q`, setting `TRTMC_CONSISTENCY_MODEL_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY`. Every complete image case compares against the independent Diffusers FP32 pipeline with identical initial noise. FP32 pixels must agree within 0.002, mean absolute error within 0.001, and PSNR at least 45 dB; fp16 pixels within 0.03, mean absolute error within 0.002, and PSNR at least 50 dB. The cases exercise generated and replayed noise with different class labels in both precisions.

## Precision

fp16 is the default: 4.1x (B200) to 4.4x (B300) faster than FP32 for the same images up to fp16 rounding. `--precision fp32` builds the previous FP32 engine (TF32 disabled). Engine I/O, the boundary scalings and the GroupNorm statistics stay FP32 in both; the fp16 engine runs the convolutions, the attention and the time and class embeddings in fp16 (the attention softmax is already FP32 in the Diffusers attention blocks).

TensorRT 11.5, one image, medians of interleaved runs ("request" includes the input and output copies). Image error against the Diffusers FP32 pipeline on 32 held-out class and noise pairs, pixels in [0, 1]:

| Item | FP32 | fp16 (default) |
|---|---|---|
| Request B200 | 12.6 ms | 3.08 ms (4.1x) |
| Request B300 | 12.25 ms | 2.78 ms (4.4x) |
| Plan size | 1692 MiB | 583 MiB |
| PSNR, mean / worst (B200) | 122 / 114 dB | 69 / 59 dB |
| Largest pixel error (B200) | 1e-5 | 0.005 |
| LPIPS (AlexNet), mean (B200) | 0 | 1e-5 |
| Non-finite values | 0 | 0 |
