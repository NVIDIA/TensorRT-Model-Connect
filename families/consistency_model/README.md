# ImageNet64 consistency generation

Supports `openai/diffusers-cd_imagenet64_l2` through `class_id_to_image`. A class ordinal 0–999 selects the published ImageNet vocabulary. The native runtime returns one 64×64 RGB float32 image using the checkpoint's one-step consistency sampler. It owns noise initialization, class validation, a complete FP32 UNet engine, scheduler boundary scalings, clipping, and image layout.

An optional `initial_latents` tensor supplies 12,288 float32 values in NCHW [1,3,64,64], interpreted as the unscaled initial Gaussian noise accepted by the official pipeline. Empty replay selects portable SplitMix64/Box–Muller noise from the `seed` config (default zero). The one-step profile has no text input, batching, cache, quantization or multi-step controls.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/consistency_model/tests --e2e-model consistency_model -q`, setting `TRTMC_CONSISTENCY_MODEL_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY`. Both complete image cases compare against the independent Diffusers pipeline with identical initial noise. All pixels must agree within 0.002, mean absolute error within 0.001, and PSNR at least 45 dB. The cases exercise generated and replayed noise with different class labels.
