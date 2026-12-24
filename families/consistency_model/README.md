# ImageNet64 consistency generation

Supports `openai/diffusers-cd_imagenet64_l2` through `class_id_to_image`. A class ordinal 0–999 selects the published ImageNet vocabulary. The native runtime returns one 64×64 RGB float32 image using the checkpoint's one-step consistency sampler. It owns noise initialization, class validation, a complete UNet engine (fp16 by default, FP32 with `--precision fp32`), scheduler boundary scalings, clipping, and image layout.

An optional `initial_latents` tensor supplies 12,288 float32 values in NCHW [1,3,64,64], interpreted as the unscaled initial Gaussian noise accepted by the official pipeline. Empty replay selects portable SplitMix64/Box–Muller noise from the `seed` config (default zero). The one-step profile has no text input, batching, cache or multi-step controls.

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

## Quantization

`--quantization fp8` (with the default fp16 precision) builds a static FP8 (e4m3) engine from the FP32 checkpoint; the default stays `--quantization none`. 72 UNet convolutions run in FP8: both 3x3 convolutions of every resnet block, including the down- and upsampling blocks. `conv_in`, `conv_out` and the 1x1 skip `conv_shortcut` stay fp16, as do the linear layers, GroupNorm and attention. Weights use one scale per tensor (`max(abs(w)) / 448`). Activation scales are static, calibrated once offline over 512 class and noise pairs with `calibrate_fp8_scales.py`, and read from `fp8_activation_scales.json`. Users do not run calibration.

Same setup as above, FP8 against the fp16 default:

| Item | fp16 (default) | FP8 |
|---|---|---|
| Request B200 | 3.08 ms | 2.83 ms (1.09x) |
| Request B300 | 2.78 ms | 2.56 ms (1.08x) |
| Plan size | 583 MiB | 370 MiB |
| PSNR, mean / worst (B200) | 69 / 59 dB | 43 / 37 dB |
| Largest pixel error (B200) | 0.005 | 0.10 |
| LPIPS (AlexNet), mean / worst (B200) | 1e-5 / 1e-4 | 0.003 / 0.018 |
| Non-finite values | 0 | 0 |

Quantizing only the first convolution of each resnet block lowers the error (PSNR about 49 dB) but halves the speed gain (1.05x). The FP8 E2E cases bound the largest pixel error, the mean absolute error and the PSNR at 0.1 / 0.008 / 40 dB (generated noise) and 0.4 / 0.018 / 31 dB (replayed noise); measured on B200 and B300 at most 0.031 / 0.0051 / 43.7 dB and 0.26 / 0.0115 / 34.8 dB. Builds with all activation scales multiplied by 0.3 fail both cases (mean absolute error 0.018 and 0.026 to 0.028, PSNR 32.5 and 27 to 28 dB); x0.1 fails them by far.
