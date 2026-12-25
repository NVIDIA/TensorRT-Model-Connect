# Motif-Video 2B

`Motif-Technologies/Motif-Video-2B` implements `text_to_video` through TensorRT text-conditioning, video-denoising and causal Wan VAE engines, built in BF16 by default (`--precision bf16`) or FP32 (`--precision fp32`). Native code owns tokenization, padding masks, the published APG recipe (scale 8, momentum 0.1, per-frame norm threshold 12, eta 1), Euler integration and portable Gaussian initialization. APG momentum is reset for each request; its projection uses host double arithmetic as in the publisher implementation.

The initial profile returns nine ordered 256×256 RGB frames, with no declared presentation timestamps. It accepts one ASCII prompt, truncated to 512 tokens, on one GPU. Configure `num_steps` from 1–1000 (default 50) and a UInt32 `seed`. Replay contains 49152 finite NCTHW values `[1,16,3,32,32]`. Empty negative text and the checkpoint's APG settings are fixed in this profile. Image-conditioned generation, quantization and KV caching are unsupported.

This profile reproduces the public `MotifVideoPipeline.from_pretrained` loading path: `model_index.json` selects FlowMatch Euler with unit shift. The scheduler file also retains older DPM++ settings, and the model card recommends that alternative; this profile makes no DPM++ claim. The text encoder's 1024-position local window covers every pair in the 512-token profile while preserving its distinct local/global rotary positions. Production inference uses only the family DSO and public Task SDK.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family motif_video --task text_to_video --precision bf16 --output model.bundle`. Set `TRTMC_MOTIF_VIDEO_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` and select `pytest families/motif_video/tests --e2e-model motif_video` for full-video comparisons of the FP32 and BF16 builds (two cases each) against the pinned, unmodified FP32 Diffusers pipeline, including all decoded frames and seeded/replayed initialization.

## Precision

The BF16 build runs the three engines in BF16. RMS norm statistics, the
timestep embedding input and the output range mapping stay FP32. FP16 is not
offered: the FP16 denoiser gives non-finite outputs. Measured with TensorRT
11.5.0.63, one GPU per job, 50 steps (100 denoiser calls with APG).

| Item | FP32 | BF16 (default) | BF16 vs FP32 |
|---|---|---|---|
| Denoiser call, B200 / B300 | 77.3 / 71.4 ms | 11.50 / 11.23 ms | 6.7x / 6.4x |
| Text encoder call / VAE call, B200 | 72.9 / 111.2 ms | 5.64 / 7.31 ms | 12.9x / 15.2x |
| Request estimate (2 text + 100 denoiser + 1 VAE calls), B200 | 7.99 s | 1.17 s | 6.8x |
| Plans (text / denoiser) | 14.8 / 7.6 GB | 7.4 / 3.8 GB | -50% |
| Bundle | | 12.0 GB | |
| LPIPS / PSNR vs PyTorch FP32, 8 prompts, 50 steps, B300 | 0.0000 / 74 dB | 0.126 / 25.3 dB | |
| E2E cases vs Diffusers FP32 (2 and 3 steps), PSNR, B200 and B300 | 113 / 103 dB | 37.7 / 30.5 dB | |

PyTorch with the whole pipeline in BF16 moves the video about as far from
PyTorch FP32 (LPIPS 0.112).
