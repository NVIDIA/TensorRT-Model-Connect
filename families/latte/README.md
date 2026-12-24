# Latte-1

The Latte family builds [Latte-1](https://huggingface.co/maxin-cn/Latte-1) and
serves the `text_to_video` task through the CLI and C/C++ SDK. The default
build uses FP16 for the denoiser (`--precision fp16`; the T5 encoder and the
VAE decoder stay FP32), sixteen 512×512 frames and one prompt per request.
`--precision fp32` builds every engine in FP32. The bundle
contains a T5 encoder, a spatial/temporal denoiser and the default framewise
AutoencoderKL decoder. The native pipeline uses deterministic DDIM sampling
with leading timesteps. Its caption profile uses `clean_caption=False` and
`mask_feature=True` in Diffusers.

```bash
python -m tensorrt_model_connect build maxin-cn/Latte-1 --precision fp16 -o latte-1.bundle
trtmc generate-video latte-1.bundle --prompt "A red sailboat glides across a lake" --output frames
```

Supply `--seed` to repeat the Torch-compatible CPU initial noise or supply
FP32 SDK initial latents in NCTHW order, with shape `[1, 4, 16, 64, 64]`. The
model's tokenizer is exported from the checkpoint at build time. The family
uses the diffusion checkpoint as supplied, with no remote Python code.

## Precision

The FP16 denoiser uses TensorRT fused attention and optimization level 3; the
FP32 denoiser keeps explicit attention. Measured with TensorRT 11.5.0.63, one
GPU per job.

| Item | FP32 | FP16 (default) | FP16 vs FP32 |
|---|---|---|---|
| Denoiser call, B200 / B300 | 910.7 / 705.7 ms | 48.5 / 47.5 ms | 18.8x / 14.9x |
| CLI request (40 steps, guidance), B200 / B300 | 90.0 / 80.2 s | 19.9 / 25.0 s | 4.5x / 3.2x |
| Bundle | 23.58 GB | 21.50 GB | -9% |
| LPIPS / PSNR vs PyTorch FP32, 8 prompts, B200 | 0.0008 / 67.4 dB | 0.062 / 26.9 dB | |
| E2E case PSNR vs Diffusers FP32 (mean, min), B200 / B300 | | 29.6, 28.4 / 28.1, 26.4 dB | |

The CLI request time includes loading the plans (about 16 s, mostly the FP32
T5 plan). PyTorch with the denoiser in FP16 moves the video as far (LPIPS
0.069). A BF16 denoiser is as fast as FP16 but moves the video much further
(LPIPS 0.37), so it is not offered.
