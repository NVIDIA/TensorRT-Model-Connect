# Kandinsky 2.2 decoder

`kandinsky-community/kandinsky-2-2-decoder` implements `embedding_to_image` through a TensorRT UNet and MoVQ decoder, built in fp16 by default. The input is one 1280-coordinate image embedding in the checkpoint's conditioning space. An optional negative embedding has the same size; empty negative conditioning means the zero vector. Every coordinate must be finite. No prior, tokenizer or text encoder is part of this decoder checkpoint.

The fixed profile produces one 512×512 RGB image on one GPU. Native execution owns classifier-free guidance and the published fixed-small DDPM sampler, including clipping the predicted original sample to [-1,1]. `num_steps` is 1–999 (default 50), `guidance_scale` is finite and nonnegative (default 4, at most one disables guidance), and `seed` is a UInt32. The checkpoint's step offset excludes 1000-step sampling.

Initialization and DDPM variance use a continuous SplitMix64/Box-Muller stream. Optional replay supplies 16384 NCHW float32 values `[1,4,64,64]`. The stream always consumes the initial draw, including during replay, so the seed selects the same later variance draws. This seed contract is portable and differs from PyTorch's generator. MoVQ receives the sampled latents directly with `force_not_quantize=True`, as in the official pipeline.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family kandinsky22 --task embedding_to_image --output model.bundle`. Select `pytest families/kandinsky22/tests --e2e-model kandinsky22` with `TRTMC_KANDINSKY22_MODEL_DIR`, `TRTMC_BINARY` `TRTMC_RUNTIME_ROOT`, and `TRTMC_NATIVE_BUILD_DIR` set. The independent official pipeline uses identical declared noise operands for full-image comparisons. Dynamic KV caching, quantization, batches and other image sizes are unsupported.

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
