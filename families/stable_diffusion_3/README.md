# Stable Diffusion 3 / 3.5

`stable_diffusion_3` builds a `StableDiffusion3Pipeline` checkpoint (Stable Diffusion 3.5 Medium) into one
text-to-image bundle: the CLIP-L, CLIP-G and T5 text encoders, the MMDiT denoiser and the VAE decoder, plus
the three tokenizers. The image size and the T5 sequence length are fixed at build time; the default build
is BF16 (`--precision fp32` is also supported).

```bash
trtmc build stabilityai/stable-diffusion-3.5-medium -o sd35-medium.bundle
```

## Quantization

`--quantization fp8` quantizes part of the MMDiT of a BF16 bundle at build time; the text encoders and the
VAE stay as they are. The default `none` builds exactly as before. FP8 bundles support image sides from 512
to 1024 (the calibrated range) and need an FP8-capable GPU.

```bash
trtmc build stabilityai/stable-diffusion-3.5-medium -o sd35-medium-fp8.bundle --quantization fp8
```

No ModelOpt FP8 or NVFP4 checkpoint of SD3.5 Medium is published (the official TensorRT repository has only
a BF16 ONNX transformer for Medium), so the BF16 checkpoint is quantized at build time (`quantization.py`);
FP8 weights are never stored.

| MMDiT part | `fp8` |
| --- | --- |
| Feed-forward of the image stream (`ff.net.0.proj`, `ff.net.2`) of all 24 blocks (48 projections) | FP8 W8A8 |
| Query, key and value of both streams and of the second image attention, text-stream feed-forward | BF16 |
| Attention output projections, embedders, adaLN modulation, final layer, norms, attention | BF16 |

- Per-tensor e4m3 weights with scale `amax / 448`, static per-tensor activation scales.
- Activation scales: `data/sd3.5-medium-scales.json`, the maximum of `|input|` of each projection over all
  steps of 32 real prompts at 1024 x 1024 and 512 x 512 (40 steps, guidance 4.5, both guidance branches),
  divided by 448 (`calibrate_scales.py`, a developer script). No projection was above 20x the median of its
  kind, the limit above which a projection would stay BF16. The file is tied to the model config and to the
  checkpoint weights; another checkpoint raises and names the calibration script. A checkpoint that is
  already quantized is refused.

Measured with TensorRT 11.5.0.63, 1024 x 1024, T5 length 256, bundles built by the family `build()`, one job
per GPU. MMDiT call: batch 2 (both guidance branches), median of 12 interleaved rounds of 5 calls. Image: 2 x
(CLIP-L + CLIP-G + T5), 40 MMDiT calls (40 steps) and the VAE decoder, summed from the plan timings.

| GPU | Build | MMDiT plan | Bundle | MMDiT call | Image | vs `none` |
| --- | --- | --- | --- | --- | --- | --- |
| B200 | `none` | 4.22 GiB | 16.60 GiB | 35.32 ms | 1.52 s | 1.00x |
| B200 | `fp8` | 3.80 GiB | 16.18 GiB | 33.46 ms | 1.45 s | 1.05x (MMDiT 1.06x) |
| B300 | `none` | 4.22 GiB | 16.60 GiB | 31.43 ms | 1.36 s | 1.00x |
| B300 | `fp8` | 3.80 GiB | 16.18 GiB | 30.23 ms | 1.31 s | 1.04x (MMDiT 1.04x) |

The `fp8` plan runs the 48 projections as FP8 GEMMs (engine inspector, DETAILED profiling verbosity, which
quantized builds turn on).

Quality: final images of 9 prompts (1 capybara prompt and 8 held-out prompts that were not used for
calibration), 40 steps, guidance 4.5, fixed initial latents; the native runtime against the official BF16
PyTorch pipeline. A flow-matching sampler turns small numeric differences into visible changes, so the BF16
engine itself is not identical to the PyTorch pipeline (the floor in the first row).

| Build | GPU | LPIPS vs PyTorch | PSNR vs PyTorch | LPIPS vs `none` engine | Non-finite |
| --- | --- | --- | --- | --- | --- |
| `none` | B200 | 0.069 | 27.6 dB | - | none |
| `fp8` | B200 | 0.105 | 25.2 dB | 0.100 | none |
| `none` | B300 | 0.072 | 27.5 dB | - | none |
| `fp8` | B300 | 0.107 | 25.4 dB | 0.118 | none |

The premerge E2E case `stable-diffusion-3.5-medium-fp8` holds the FP8 bundle to PSNR 22 dB and SSIM 0.93
against the PyTorch BF16 pipeline (measured 26.0 dB / 0.978 on B200, 27.5 dB / 0.984 on B300); the same build with
the activation scales x0.1 (10.5 dB) or x0.3 (15.7 dB) fails, and so does the pipeline without guidance
(13.6 dB / 0.62).

Measured and not used (B200, TensorRT 11.5, same prompts; LPIPS against the PyTorch pipeline, MMDiT call):

| Recipe | Projections | MMDiT call | LPIPS |
| --- | --- | --- | --- |
| `none` | 0 | 35.3 to 35.8 ms | 0.069 to 0.078 |
| all block projections but the attention outputs | 277 | 31.7 ms (1.12x) | 0.180 |
| same without the text-stream feed-forward | 231 | 32.1 ms (1.11x) | 0.139 |
| same without both feed-forward output projections | 230 | 32.7 ms (1.09x) | 0.132 |
| image stream only (q, k, v, second attention, feed-forward) | 159 | 32.1 ms (1.11x) | 0.169 |
| feed-forward of both streams | 94 | 33.2 ms (1.07x) | 0.123 |
| feed-forward of the image stream (shipped) | 48 | 33.5 ms (1.06x) | 0.105 to 0.107 |

The text stream has heavy-tailed feed-forward inputs (calibrated maximum up to 412 against a median of 22);
quantizing it, or the attention projections, adds more image change than speed.

NVFP4 (not shipped): on top of the shipped FP8 recipe, NVFP4 W4A4 (E2M1 weights, one e4m3 scale per 16
inputs, run-time block-quantized activations) on the image `ff.net.0.proj` gave LPIPS 0.250 against the
`none` engine (2.5x the FP8 0.100) at 34.0 ms (0.98x of FP8); on both image feed-forward projections 0.330
(3.3x) at 33.6 ms (1.00x of FP8). NVFP4 on wider recipes was also lossier and not faster than FP8 (all 277
projections: 34.4 ms, LPIPS 0.414). The feed-forward GEMMs are small (width 1536, 8192 rows), so the FP4
GEMM gain is cancelled by the run-time activation quantization.

The T5 encoder (2 x 13.7 ms on B200) is about 2% of an image; it is not quantized.

## Not supported

Image-to-image, inpainting, ControlNet and IP-Adapter pipelines, batched generation, FP16 builds, quantized
FP32 builds, NVFP4, and a quantized text encoder or VAE.
