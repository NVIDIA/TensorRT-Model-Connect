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

## FP8 quantization

`--quantization fp8` quantizes the T5-XXL text encoder of the original
checkpoint at build time; no FP8 or NVFP4 checkpoint and no official
quantization config exist for Latte-1. The denoiser keeps the build precision
and the VAE decoder stays FP32. The default stays `--quantization none`. The
gain is size and plan loading time: the bundle is 2.3x smaller and a CLI
request, which loads the plans, is 1.8x faster; the denoiser, which takes most
of the compute, is unchanged.

### Summary

TensorRT 11.5.0.63, against the default build (FP16 denoiser, T5 and VAE FP32).

| Item | default | FP8 | FP8 vs default |
|---|---|---|---|
| T5 plan | 18172 MiB | 6557 MiB | -64% |
| Bundle | 21.50 GB | 9.32 GB | -57% |
| T5 call, B200 | 36.13 ms | 6.99 ms | 5.2x |
| CLI request, B200 / B300 | 19.9 / 25.0 s | 11.3 / 13.4 s | 1.76x / 1.87x |
| LPIPS / PSNR vs PyTorch FP32, 8 prompts, B200 | 0.069 / 26.6 dB | 0.125 / 22.8 dB | +0.056 LPIPS |
| LPIPS vs default build, 8 prompts, B200 | | 0.110 | |
| E2E case PSNR vs Diffusers FP32 (mean, min), B200 / B300 | 29.6, 28.4 / 28.1, 26.4 dB | 28.5, 26.8 / 25.4, 23.9 dB | -1.1 / -2.7 dB |
| Non-finite outputs | 0 | 0 | none |

Quality rows: the bundle's T5 and denoiser plans inside the Diffusers pipeline,
PyTorch FP32 VAE, 8 held-out prompts (none in the calibration set), 40 steps,
guidance 7.5, same initial noise; LPIPS (AlexNet) and PSNR over all 16 frames.
The E2E case `latte-1-fp8` bounds the mean / lowest frame PSNR at 22.5 / 21.5
dB; with every activation scale multiplied by 0.1 or 0.3 it gives 8.4 to 8.6
and 20.0 to 20.3 dB (mean) on B200 and B300 and fails.

### Recipe

| Choice | Decision |
|---|---|
| Quantized | T5 `layer.0.SelfAttention.q`, `.k`, `.v` and `layer.1.DenseReluDense.wi_0`, `.wi_1`, `.wo` of the 24 encoder blocks (140 of 144; see outlier rule) |
| Kept unquantized (fp32) | token embedding, relative attention bias, layer norms and final norm, attention output projection `o` |
| Not quantized | denoiser and VAE decoder (see the denoiser study below) |
| Graph | T5 graph in fp32: `input -> Quantize -> Dequantize(fp32) -> MatMul`, weight `FP8 constant -> Dequantize(fp32)` |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static per tensor, max calibration on the Diffusers pipeline (fp32) over 128 prompts of `Gustavosta/Stable-Diffusion-Prompts` plus the empty negative prompt (`calibrate_fp8_scales.py`) |
| Outlier rule | a scale above 20x the median of the same projection stays unquantized (`null`); measured: `wo` of blocks 7, 10, 22 and 23 |
| Scale file | `fp8_activation_scales.json`, keyed by the T5 config plus two weight sums |
| Checks | an already-quantized text encoder, another T5 checkpoint (scale key) and other formats are refused |

### Denoiser study (not shipped)

FP8 Q/DQ on denoiser linears, FP16 base, B200 (B300 in brackets), static
scales from 32 calibration prompts, LPIPS vs PyTorch FP32 over 8 held-out
prompts.

| Denoiser variant | Call | Plan | LPIPS |
|---|---|---|---|
| FP16 (default) | 48.5 [47.5] ms | 2058 MiB | 0.062 |
| FP8 feed-forward (`ff.net.0.proj`, `ff.net.2`) | 40.2-41.7 [39.6] ms | 1503 MiB | 0.184 |
| FP8 feed-forward + spatial q/k/v | 38.4 [37.4] ms | 1290 MiB | 0.188 |
| FP8 first feed-forward linear only | 45.2 ms | | 0.170 |
| FP8 feed-forward, first and last two blocks FP16 | 41.6 ms | | 0.158 |
| FP8 spatial q/k/v only | 46.1 ms | | 0.120 |

Every FP8 denoiser variant moves the video 2x to 3x as far as FP16 does for a
1.05x to 1.27x faster call, so it is not offered. FP8 on the attention output
projections does not build with TensorRT 11.5: an FP8 Quantize right after the
fused attention is refused.
