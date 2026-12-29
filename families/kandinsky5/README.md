# Kandinsky 5 T2I Lite

`kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers` implements `text_to_image` through four TensorRT engines: the complete Qwen2.5-VL text backbone, CLIP pooled text encoder, 50-block image flow transformer, and VAE decoder. Native code owns both tokenizers, the published 41-token Qwen prefix removal, classifier-free guidance, static-shift Euler integration, and Gaussian initialization. The default build runs the image transformer in BF16, as the publisher's BF16 pipeline does; the FP32 build preserves the publisher's explicit BF16 rounding inside rotary attention.

The initial profile generates one 1024×1024 RGB image on one GPU, matching the official square resolution. It accepts up to 64 KiB of ASCII input that stays ASCII after HTML entity decoding and whitespace cleanup. Prompts must fit the full 553-token Qwen template (up to 512 retained positions); CLIP truncates to 77 tokens and retains EOS. Both text encoders use the same HTML entity and whitespace cleanup. Tokenizer control tokens are rejected. Configure `num_steps` in 1–1000 (default 50), finite nonnegative `guidance_scale` (default 3.5; at most one disables guidance), and a UInt32 `seed`. Replay contains 262144 finite NCHW values `[1,16,128,128]` before conversion to the transformer's channels-last image layout. Native initialization uses the family's portable SplitMix64/Box-Muller stream. KV caching is unsupported; FP8 quantization is described below.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family kandinsky5 --task text_to_image --output model.bundle` (BF16, the default) or add `--precision fp32` for the FP32 replay build. Building and running new bundles requires TVM-FFI BYOK and CUDA-enabled LibTorch for the publisher’s FP32 arithmetic in the text encoders, and in the FP32 build also for the image transformer and its rotary rounding. Production inference uses the family DSO and public Task SDK. For FP32 replay, use the same cuBLAS libraries for LibTorch in native inference and in the PyTorch reference.

Configure the native build with `TRTMC_BUILD_TESTS=ON` and build `test_kandinsky5_sdk_cpp`, `trtmc_model_kandinsky5`, and `trtmc_backend_trt`. For a source build, prepend the directory containing `libtrtmc_model_kandinsky5.so` and `libtrtmc_byok_tvm_ffi.so` to `CMAKE_PREFIX_PATH` so Python can build the denoiser plan. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing the family and backend libraries. Leave `TRTMC_KANDINSKY5_MODEL_DIR` unset to use the cached pinned revision. If you override it, point it at a checkout of `c0158b5b20858d1fc02088db7ed4d805a296498b`. Set `TRTMC_BINARY`, then run `pytest families/kandinsky5/tests --e2e-model kandinsky5` for the pinned full-image Diffusers comparisons. The FP32 cases cover unguided seeded generation and guided replay with the FP32 build; the BF16 case covers guided replay with the default build.

## BF16 build

`--precision bf16` (the default) casts the image transformer to BF16 as `from_pretrained(torch_dtype=torch.bfloat16)` loads it: the time embedding and the modulations stay FP32, and the timestep enters in BF16 as in the publisher's pipeline. The transformer then uses TensorRT's own kernels, without the FP32 LibTorch bindings. The Qwen2.5-VL and CLIP text encoders and the VAE decoder are the same engines as in the FP32 build, and the engine inputs and outputs stay FP32, so the runtime and the bundle layout do not change. `--precision fp32` keeps the FP32 build.

TensorRT 11.5, one guided 1024×1024 image with 50 steps (100 transformer calls), median of the timed requests after one warm-up request in the native SDK; quality is LPIPS (AlexNet; mean, worst) and PSNR of the final image against the Diffusers FP32 pipeline on 8 held-out Parti prompts with seeded noise:

| Build | Request B200 (s) | Request B300 (s) | Bundle (GiB) | LPIPS vs FP32 | PSNR (dB) |
|---|---|---|---|---|---|
| FP32 | 94.6 | 87.3 | 49.5 | - | - |
| BF16 (default) | 6.39 | 7.04 | 39.5 | 0.074 (0.217) on B200, 0.073 (0.237) on B300 | 28.7 |

For scale, the publisher's PyTorch BF16 pipeline is at LPIPS 0.095 (0.238) from FP32 on the same prompts. No output was non-finite. The BF16 E2E case replays 3 guided steps from fixed noise and requires a mean absolute pixel error of at most 0.013 and a PSNR of at least 34 dB against Diffusers FP32 (measured 0.0091 to 0.0093 and 37.3 to 37.4 dB).

## FP8 quantization

`--quantization fp8` (on the default BF16 build; the default stays `--quantization none`) quantizes the feed-forward input projection (`feed_forward.in_layer`) of the 50 image transformer blocks at build time. No FP8 checkpoint of this model is published, so the build quantizes the checkpoint itself: per-tensor FP8 weights with scale `amax / 448` (rounded to BF16) and static per-tensor input scales, calibrated once with `python -m families.kandinsky5.calibrate_fp8_scales CHECKPOINT` (24 Parti prompts, all 50 guided steps of the BF16 Diffusers pipeline, `max(abs(input)) / 448`) and stored in `fp8_activation_scales.json`. FP8 weights are never stored. The feed-forward output projection, the attention projections, the text blocks, the text encoders and the VAE stay as in the BF16 build. The plan has 50 FP8 GEMMs.

TensorRT 11.5, same setup as the BF16 table above (8 held-out prompts, not in the calibration set):

| Build | Request B200 (s) | Request B300 (s) | Transformer plan (MiB) | LPIPS vs FP32, B200 | LPIPS vs FP32, B300 | LPIPS vs BF16 build, B200 |
|---|---|---|---|---|---|---|
| BF16 (default) | 6.39 | 7.04 | 12671 | 0.074 (0.217) | 0.073 (0.237) | - |
| FP8 feed-forward input | 6.26 | 5.82 | 11424 | 0.118 (0.290) | 0.109 (0.235) | 0.102 (0.194) |

FP8 is 1.02x (B200) and 1.21x (B300) faster per image than BF16 and its transformer plan is 10% smaller. Its error is close to that of the publisher's PyTorch BF16 pipeline, which is at LPIPS 0.095 (0.238) from FP32 on the same prompts. No output was non-finite. The FP8 E2E case replays 3 guided steps and requires a mean absolute pixel error of at most 0.015 and a PSNR of at least 34 dB against Diffusers FP32 (measured 0.0117 to 0.0119 and 35.6 to 35.7 dB); with all input scales multiplied by 0.3 (32.7 to 32.8 dB) or 0.1 (25.3 dB) it fails on both GPUs.

Other recipes were measured per transformer call on top of a TensorRT BF16 plan and rejected; LPIPS (mean, worst) is against the BF16 plan:

| Recipe | Linears | Call B200 (ms) | Call B300 (ms) | LPIPS vs BF16 plan |
|---|---|---|---|---|
| BF16 | 0 | 55.7 | 66.4 | - |
| FP8 feed-forward input (shipped) | 50 | 50.8 | 48.0 | 0.086 |
| FP8 self-attention query, key, value | 150 | - | 66.7 | 0.097 |
| FP8 feed-forward, first and last 5 blocks kept | 80 | - | 50.7 | 0.146 |
| FP8 feed-forward | 100 | 46.7 | 45.6 | 0.160 |
| FP8 feed-forward and attention inputs | 300 | 42.5 | - | 0.145 |
| NVFP4 feed-forward input | 50 | 50.2 | 48.6 | 0.265 |
| NVFP4 feed-forward | 100 | 45.4 | 44.4 | 0.317 |

FP8 hurts most in the feed-forward output projection (after GELU). Query, key and value in FP8 are no faster. NVFP4 (packed FP4 weights, FP8 scales per 16 values, dynamic activation blocks) is no faster than FP8 here and has about three times its error, so it is not offered.
