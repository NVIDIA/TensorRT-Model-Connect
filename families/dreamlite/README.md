# DreamLite

`carlofkl/DreamLite-base` implements `text_to_image` through the complete Qwen3-VL text backbone, DreamLite UNet and tiny autoencoder. The native runtime owns the generation prompt template, 34-token prefix removal, conditional and empty-negative branches, width-concatenated zero image conditioning, classifier-free guidance and dynamic-shift flow Euler sampling. The checkpoint's original UNet library name is adapted at build time to the official Diffusers `DreamLiteUNetModel`; weights and model math are retained.

The initial profile generates one 512×512 RGB image on one GPU. It accepts ASCII prompts up to 16 KiB, truncating the complete template to 234 tokens and retaining up to 200 conditioning positions. Tokenizer control tokens are rejected. Configure `num_steps` from 1–1000 (default 30), finite nonnegative `guidance_scale` (default 3.5), and a UInt32 `seed`. Initialization uses MT19937 with 24-bit uniforms and a sixteen-value Box–Muller transform, matching the public PyTorch CPU generator to FP32 arithmetic precision. Initial-latent replay and image editing are unsupported by this profile.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family dreamlite --task text_to_image --output model.bundle` (fp16 by default; `--precision fp32` keeps the FP32 engines). Production inference uses the family DSO and public Task SDK. Set `TRTMC_DREAMLITE_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` and select `pytest families/dreamlite/tests --e2e-model dreamlite` for complete image comparisons against the unmodified official FP32 pipeline with a seeded CPU generator. The FP32 cases require a largest pixel error of 0.002, a mean pixel error of 0.001 and a PSNR of at least 45 dB; the fp16 cases carry their own bounds in their manifest. The reference independently loads all published component classes and weights.

Configure the native build with `TRTMC_BUILD_TESTS=ON` and build `test_dreamlite_sdk_cpp`, `trtmc_model_dreamlite`, and `trtmc_backend_trt`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing the family and backend libraries.

## Precision

`--precision fp16` (default) and `--precision fp32` build the same three engines. In fp16 the Qwen3-VL text backbone, the UNet and the tiny autoencoder run in fp16 while every engine input and output stays FP32, so the runtime is the same for both precisions. TensorRT 11.5, 512×512, one request with the default 30 steps and guidance 3.5 (60 UNet calls); quality on 8 held-out prompts against the Diffusers FP32 pipeline with the same seeds:

| Build | Request B200 / B300 | GPU time per request B200 / B300 | UNet call B200 / B300 | Engines | LPIPS vs Diffusers FP32 B200 / B300 | PSNR B200 / B300 |
|---|---|---|---|---|---|---|
| fp32 | 1420 / 1307 ms | 1412 / 1291 ms | 23.3 / 21.3 ms | 7.9 GiB | 0.0000 / 0.003 | 79.7 / 55.5 dB |
| fp16 (default) | 311 / 388 ms (4.6x / 3.4x) | 300 / 290 ms | 4.9 / 4.8 ms | 4.0 GiB | 0.007 / 0.027 | 44.1 / 39.8 dB |

The request time is the whole request driven from Python (two text calls, 60 UNet calls, the decoder and the sampling); the B300 host adds more time per call. The largest fp16 LPIPS (0.15) comes from one prompt whose own Diffusers fp16 run is at 0.16 from FP32; the Diffusers pipeline in fp16 is at LPIPS 0.022 and in bf16 at 0.052 from its FP32 run. The largest activation of the text backbone over 18 prompts up to the 234-token limit is 18,400, within the fp16 range. No build produced a non-finite pixel. The fp16 build takes about 12 minutes (FP32: about 2).

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`) runs both feed-forward products (`ff.net.0.proj`, `ff.net.2`) of the 14 transformer blocks in the UNet down blocks as FP8 GEMMs (28 products). No FP8 checkpoint of DreamLite exists, so the build quantizes the original weights per tensor (`amax / 448`) and computes the static input scales itself: the fp16 Diffusers pipeline runs the 8 calibration prompts written in `quantization.py` (30 steps, guidance 3.5, fixed seeds) on the build GPU, and each input scale is the largest absolute input over every step and both guidance branches divided by 448. Nothing derived from the weights is stored. The mid and up blocks, attention, the convolutions, the text backbone and the decoder stay fp16. The default stays `--quantization none`.

TensorRT 11.5, same request and prompts as above:

| Build | Request B200 / B300 | GPU time per request B200 / B300 | UNet plan | LPIPS vs Diffusers FP32 B200 / B300 | PSNR B200 / B300 |
|---|---|---|---|---|---|
| fp16 (default) | 311 / 388 ms | 300 / 290 ms | 757 MiB | 0.007 / 0.027 | 44.1 / 39.8 dB |
| fp16 + FP8 | 340 / 400 ms (0.91x / 0.97x) | 289 / 281 ms (1.04x / 1.03x) | 693 MiB | 0.042 / 0.028 | 36.0 / 36.4 dB |

The FP8 GEMMs are faster, but a request alternates the conditioning length between the two guidance branches, and that shape change costs the FP8 plan more host time than the fp16 plan, so the whole request is slightly slower. Larger recipes give more GPU time but lose quality: all 36 blocks' feed-forward products 1.05x to 1.08x per UNet call at LPIPS 0.07, plus attention projections no further gain at LPIPS 0.08 to 0.10; FP8 pointwise convolutions give no gain. NVFP4 for the same products is 0.98x to 0.99x of FP8 per UNet call at 2.3x to 3.3x its LPIPS, so it is not offered.

