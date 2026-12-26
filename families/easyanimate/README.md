# EasyAnimate V5.1

`alibaba-pai/EasyAnimateV5.1-12b-zh` implements `text_to_video` through complete TensorRT text conditioning, 48-layer video denoising and Magvit VAE decoding, built in BF16 by default or in FP32. Native code owns the chat template, tokenization, text padding, classifier-free guidance, dynamically shifted Euler integration and portable Gaussian initialization. The text path reproduces the penultimate Qwen2-VL hidden state, including sequential positions for padded tokens; the published denoiser attends to all 256 retained rows.

The initial profile returns nine ordered 256×256 RGB frames on one GPU, without declared presentation timestamps. It accepts ASCII text, basic CJK ideographs (U+4E00–U+9FFF) and common CJK punctuation (、。！，：；？), truncating the templated input to 256 tokens. Tokenizer control sequences are rejected. Configure `num_steps` from 1–1000 (default 50), finite nonnegative `guidance_scale` (default 5; at most one disables guidance), and a UInt32 `seed`. Empty negative text is fixed in this profile. Replay contains 49152 finite NCTHW values `[1,16,3,32,32]`; native initialization uses the family's SplitMix64/Box-Muller stream. KV caching and image-conditioned generation are unsupported; see Quantization for `--quantization fp8` and `--quantization nvfp4`.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family easyanimate --task text_to_video --output model.bundle` (BF16; add `--precision fp32` for the FP32 engines). Production inference uses the family DSO and public Task SDK. Set `TRTMC_EASYANIMATE_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` and select `pytest families/easyanimate/tests --e2e-model easyanimate` for complete pinned publisher video comparisons with Chinese and English prompts, including all nine decoded frames, seeded generation and guided replay.

The transformer checkpoint retains separate text-attention parameter names. The builder maps these one to one to Diffusers joint-attention projections and requires a complete, shape-matching parameter inventory. The E2E oracle loads the original names directly in the publisher implementation, independently of this adapter. Clone [EasyAnimate](https://github.com/aigc-apps/EasyAnimate) at `c2a70d17daa1549a22129d0cd0e02053ecccd75c`, install the family `requirements.txt`, and set `TRTMC_REFERENCE_SOURCE_DIR` to that unmodified checkout for local validation. The family declares the same repository and revision for CI provisioning.

## Precision

The default build runs the Qwen2-VL text encoder, the denoiser and the VAE decoder in BF16: weights, matrix products, convolutions, attention and hidden states are BF16, while normalization statistics and the rotary embedding run in FP32, as in the BF16 publisher pipeline. The engines still read and write FP32 tensors, so the runtime and the bundle layout are the same for both precisions. `--precision fp32` builds the FP32 engines (TF32 off).

TensorRT 11.5, nine 256×256 frames, 50 guided steps (2 text-encoder calls, 100 denoiser calls, 1 decode), GPU time of the engines:

| GPU | Precision | Denoiser call | Request | Bundle |
|---|---|---|---|---|
| B200 | FP32 | 255.6 ms | 25.93 s | 69.7 GiB |
| B200 | BF16 | 17.3 ms | 1.77 s (14.7x) | 34.9 GiB |
| B300 | FP32 | 228.7 ms | 23.20 s | 69.7 GiB |
| B300 | BF16 | 17.9 ms | 1.82 s (12.7x) | 34.9 GiB |

Quality on 8 held-out prompts (English and Chinese, 50 steps, guidance 5, seeds 1000–1007) against the publisher PyTorch FP32 pipeline, mean over all nine frames: the FP32 engines give PSNR 69.8 dB (LPIPS 0.000); the BF16 engines give LPIPS 0.070 (max 0.238) and PSNR 25.0 dB, the same class as the publisher pipeline run in BF16 (LPIPS 0.056, max 0.104, PSNR 25.1 dB). Fifty guided steps amplify small numeric differences, so every reduced-precision run lands on a nearby but different video. No output was non-finite.

The E2E test reads every manifest; each case may set its own bounds. The BF16 cases compare against the publisher FP32 pipeline: the two-step unguided case measured MAE 0.0022 and PSNR 51.0 dB on B200 (bounds 0.006, 44 dB, largest pixel error 0.1), the three-step guided replay MAE 0.0090 and PSNR 34.8 dB (bounds 0.025, 30 dB). The FP32 cases keep their bounds (0.002 per pixel, MAE 0.001, 45 dB).

## Quantization

`--quantization none` (default) builds the BF16 engines. `--quantization fp8` and `--quantization nvfp4` quantize the matrix products of the 48 denoiser blocks from the BF16 checkpoint; the text encoder, the VAE decoder, attention, norms and all other layers stay BF16. Both need `--precision bf16` (the default).

| Option | Denoiser projections | Weights | Activations |
|---|---|---|---|
| `fp8` | video and text q/k/v (`attn1.to_q/k/v`, `attn1.add_q/k/v_proj`), video and text feed-forward (`ff.net.0.proj`, `ff.net.2`, `txt_ff.net.0.proj`, `txt_ff.net.2`) | FP8 E4M3, per tensor (`amax/448`) | FP8 E4M3, static per tensor |
| `nvfp4` | feed-forward as NVFP4; q/k/v as in `fp8` | NVFP4 E2M1, 16-value blocks with FP8 scales and a per-tensor FP32 scale | NVFP4, dynamic 16-value blocks |

The static activation scales are in `fp8_activation_scales.json` (key `easyanimate-h3072-l48-t3584`, 480 entries): the largest absolute input of each projection over 32 prompts (16 scenes, English and Chinese) and all 50 guided steps of the publisher BF16 pipeline, divided by 448, rounded up to BF16. `calibrate_fp8_scales.py` regenerates the file. The attention output projections (`to_out`, `add_out_proj`) stay BF16.

TensorRT 11.5, nine 256×256 frames, 50 guided steps, GPU time of the engines (speed-up against the BF16 default):

| GPU | Option | Denoiser call | Request | Bundle |
|---|---|---|---|---|
| B200 | none (BF16) | 17.3 ms | 1.77 s | 34.9 GiB |
| B200 | fp8 | 13.9 ms | 1.43 s (1.24x) | 25.7 GiB |
| B200 | nvfp4 | 13.0 ms | 1.34 s (1.32x) | 22.7 GiB |
| B300 | none (BF16) | 17.9 ms | 1.82 s | 34.9 GiB |
| B300 | fp8 | 13.1 ms | 1.34 s (1.36x) | 25.7 GiB |
| B300 | nvfp4 | 12.3 ms | 1.26 s (1.44x) | 22.7 GiB |

Quality (LPIPS, AlexNet, mean over the nine frames; 50 steps, guidance 5, held-out prompts and seeds):

| Run | vs publisher FP32 pipeline, mean / max | vs BF16 engines, mean / max |
|---|---|---|
| B200, 8 prompts: BF16 engines | 0.070 / 0.238 | 0 |
| B200, 8 prompts: fp8 | 0.054 / 0.114 | 0.072 / 0.237 |
| B200, 8 prompts: nvfp4 | 0.116 / 0.171 | 0.139 / 0.243 |
| B300, 12 prompts: BF16 engines | 0.064 / 0.225 | 0 |
| B300, 12 prompts: fp8 | 0.074 / 0.247 | 0.070 |
| B300, 12 prompts: nvfp4 | 0.147 / 0.491 | 0.148 |

FP8 stays in the BF16 class. NVFP4 moves the video about twice as far (LPIPS ratio to FP8 1.8x to 2.1x): use it when speed matters more than detail. No output was non-finite.

The premerge cases `easyanimate-fp8-lake-replay` and `easyanimate-nvfp4-lake-replay` (3 guided steps, replay noise) compare against the publisher FP32 pipeline. FP8: MAE 0.0134 (B200) and 0.0132 (B300), PSNR 31.3 and 32.0 dB (bounds 0.02, 29 dB); NVFP4: MAE 0.0317 and 0.0284, PSNR 25.1 and 25.8 dB (bounds 0.045, 22.5 dB). An FP8 build with all activation scales multiplied by 0.3 (MAE 0.030, PSNR 26.7 dB on B200) or 0.1 (MAE 0.095, PSNR 17.4 dB) fails the FP8 bounds.
