# Kandinsky 2.2 decoder

`kandinsky-community/kandinsky-2-2-decoder` implements `embedding_to_image` through a TensorRT UNet and MoVQ decoder, built in fp16 by default. The input is one 1280-coordinate image embedding in the checkpoint's conditioning space. An optional negative embedding has the same size; empty negative conditioning means the zero vector. Every coordinate must be finite. No prior, tokenizer or text encoder is part of this decoder checkpoint.

The fixed profile produces one 512×512 RGB image on one GPU. Native execution owns classifier-free guidance and the published fixed-small DDPM sampler, including clipping the predicted original sample to [-1,1]. `num_steps` is 1–999 (default 50), `guidance_scale` is finite and nonnegative (default 4, at most one disables guidance), and `seed` is a UInt32. The checkpoint's step offset excludes 1000-step sampling.

Initialization and DDPM variance use a continuous SplitMix64/Box-Muller stream. Optional replay supplies 16384 NCHW float32 values `[1,4,64,64]`. The stream always consumes the initial draw, including during replay, so the seed selects the same later variance draws. This seed contract is portable and differs from PyTorch's generator. MoVQ receives the sampled latents directly with `force_not_quantize=True`, as in the official pipeline.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family kandinsky22 --task embedding_to_image --output model.bundle`. Select `pytest families/kandinsky22/tests --e2e-model kandinsky22` with `TRTMC_KANDINSKY22_MODEL_DIR`, `TRTMC_BINARY` `TRTMC_RUNTIME_ROOT`, and `TRTMC_NATIVE_BUILD_DIR` set. The independent official pipeline uses identical declared noise operands for full-image comparisons. Dynamic KV caching, batches and other image sizes are unsupported.

## Precision

`--precision fp16` (default) runs the UNet and MoVQ in fp16. Engine inputs and outputs stay FP32, and every GroupNorm computes in FP32. `--precision fp32` builds the full FP32 engines.

Measured with TensorRT 11.5 at 512×512, 50 steps and guidance 4 (100 UNet calls and one MoVQ call per image). The plans take 2396 MiB in fp16 and 6919 MiB in FP32.

| GPU | Precision | UNet call (ms) | MoVQ (ms) | Image (ms) |
|---|---|---|---|---|
| B200 | fp32 | 27.81 | 36.67 | 2818 |
| B200 | fp16 | 3.94 | 4.46 | 398 (7.1x) |
| B300 | fp32 | 27.16 | 35.50 | 2752 |
| B300 | fp16 | 3.70 | 4.40 | 375 (7.3x) |

On 16 held-out Parti prompts (embeddings from the official prior), fp16 images match the Diffusers FP32 pipeline with PSNR 46.9 dB mean, 32.4 dB worst, and LPIPS 0.0022 mean, 0.0115 worst (B200). The same fp16 build differs between B200 and B300 by PSNR 49.6 dB mean, 34.8 dB worst, and LPIPS 0.0012 mean, so the fp16 error is close to the GPU-to-GPU noise floor. The E2E cases check fp16 against the FP32 reference with a 45 dB PSNR bound. No output was non-finite.

## Quantization

`--quantization fp8` (with the default `--precision fp16`) quantizes the UNet at build time from the original checkpoint; no FP8 checkpoint is needed. The default stays `--quantization none`.

| Part | FP8 | Stays fp16 |
|---|---|---|
| UNet | `conv1` of every resnet block, including the down- and upsampling blocks (36 convolutions) | `conv2`, `conv_in`, `conv_out`, `conv_shortcut`, every linear layer, attention, GroupNorm (FP32) |
| MoVQ | – | all |

Weights use one scale per tensor (`max(abs(weight)) / 448`). Each FP8 convolution input has a static per-tensor scale from `fp8_activation_scales.json`. `calibrate_fp8_scales.py` made it once with the max of the input over 128 Parti prompts, run through the official prior and the 50-step Diffusers FP32 pipeline. Users do not run calibration.

Measured with TensorRT 11.5 at 512×512, 50 steps and guidance 4:

| GPU | Build | UNet call (ms) | Image (ms) | Speed vs fp16 |
|---|---|---|---|---|
| B200 | fp16 | 3.94 | 398 | 1.00x |
| B200 | fp16 + FP8 | 3.58 | 363 | 1.10x |
| B300 | fp16 | 3.70 | 375 | 1.00x |
| B300 | fp16 + FP8 | 3.39 | 344 | 1.09x |

The plans shrink from 2396 MiB to 1900 MiB. On 16 held-out Parti prompts, FP8 images differ from the fp16 build by LPIPS 0.026 mean, 0.080 worst, and PSNR 32.3 dB mean (B200); fp16 against the FP32 reference gives LPIPS 0.002. The same FP8 build differs between B200 and B300 by PSNR 39.7 dB mean and LPIPS 0.006 mean. No output was non-finite.

Other recipes measured and not used:

| Recipe | UNet call B200 (ms) | LPIPS vs fp16, mean |
|---|---|---|
| `conv1` (used) | 3.58 | 0.026 |
| `conv1` and `conv2` | 3.36 | 0.047 |
| `conv1`, `conv2`, attention q/k/v | 3.48 | 0.048 |
| attention q/k/v only | 4.06 (slower than fp16) | 0.037 |

The premerge FP8 E2E cases (2, 5 and 6 steps) compare the FP8 build with the Diffusers FP32 pipeline; they fail when every activation scale is multiplied by 0.3 or 0.1.
