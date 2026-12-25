# AuraFlow text-to-image

The AuraFlow family builds the UMT5 encoder, AuraFlow denoiser and AutoencoderKL decoder from the
[fal/AuraFlow-v0.3](https://huggingface.co/fal/AuraFlow-v0.3) Diffusers checkpoint. It uses strongly typed BF16
TensorRT plans by default (`--precision fp32` builds FP32 plans) and the `text_to_image` task. Image dimensions are fixed when the bundle is built and default to
768 × 768. The runtime accepts a prompt, an optional negative prompt, guidance scale, a step count, and either a seed
or an initial NCHW latent tensor. The runtime accepts up to 65,536 UTF-8 bytes per prompt.

The premerge case compares native PNG output with the Diffusers pipeline using the same prompts, scheduler settings
and initial noise. The checkpoint remains subject to the [Apache License 2.0](https://huggingface.co/fal/AuraFlow-v0.3/blob/2cd8588f04c886002be4571697d84654a50e3af3/LICENSE).

## Precision

Builds use BF16 by default. The text encoder and the denoiser compute in BF16 with normalization statistics and the
timestep embedding in FP32; the VAE decoder stays FP32 in both precisions. `--precision fp32` builds FP32 plans
(TF32 off) that match the Diffusers FP32 pipeline (PSNR 74 dB on the images below).

TensorRT 11.5.0.63, 768 × 768, 50 steps, guidance 3.5. Denoiser call: median GPU time of one batch-2 (guided) call.
Request: 2 text encoder calls + 50 denoiser calls + the VAE decoder (median GPU times). The native CLI time also
includes loading the bundle.

| GPU | Precision | Denoiser call | Request | Speedup | CLI wall time | Bundle |
| --- | --- | --- | --- | --- | --- | --- |
| B200 | fp32 | 924.1 ms | 46.34 s | 1.00x | 69.9 s | 30.49 GiB |
| B200 | bf16 | 50.5 ms | 2.63 s | 17.6x | 14.8 s | 15.41 GiB |
| B300 | fp32 | 861.8 ms | 43.22 s | 1.00x | 73.6 s | 30.49 GiB |
| B300 | bf16 | 47.7 ms | 2.48 s | 17.4x | 14.6 s | 15.41 GiB |

Quality on 16 held-out prompts (same initial noise, AlexNet LPIPS, RGB PSNR): the BF16 images differ from the FP32
images by LPIPS 0.055 on average (worst 0.27) and PSNR 30.0 dB on average (worst 15.3 dB); a few prompts change
small details, as BF16 does in Diffusers. On 6 of these prompts the Diffusers BF16 pipeline differs from the
Diffusers FP32 pipeline by LPIPS 0.053 (worst 0.15) and the BF16 engine by LPIPS 0.056 (worst 0.15). No output is
non-finite. B200 and B300 give the same images.

## Quantization

`--quantization fp8` quantizes the denoiser of a BF16 bundle at build time; the UMT5 text encoder stays BF16 and
the VAE decoder FP32. The default `none` builds exactly as before.

```sh
trtmc build /path/to/snapshot --precision bf16 --quantization fp8 -o auraflow-fp8.bundle
```

No FP8 or NVFP4 checkpoint of AuraFlow v0.3 is published, so the FP32 checkpoint weights are quantized while the
plan is built (`quantization.py`); FP8 weights are never stored.

| Denoiser part | `fp8` |
| --- | --- |
| Fused query, key and value GEMM and fused SwiGLU gate and value GEMM of both streams of the 4 joint blocks and of the 32 single blocks; feed-forward down projection (`ff.out_projection`) of the 32 single blocks | FP8 W8A8 |
| Feed-forward down projections of the joint blocks | BF16 |
| Attention output projections (`to_out.0`, `to_add_out`) | BF16 |
| Patch, text, time, modulation and output layers, norms, attention | BF16 |

- Per-tensor e4m3 weights with scale `amax / 448`, static per-tensor activation scales; both Dequantize layers
  output BF16.
- Activation scales: `fp8_activation_scales.json`, the maximum of `|input|` of each projection over all 50 steps
  and both guidance branches of 32 prompts at 768 x 768 (guidance 3.5), divided by 448
  (`calibrate_fp8_scales.py`, a developer script). The largest input maximum is 346 (single-block query, key and
  value input). The file is keyed by the model config; another config raises and names the calibration script.
- With TensorRT 11.5 an FP8 Quantize right after the fused attention does not build, so the attention output
  projections stay BF16.
- Recipe choice (study builds, same method as below; denoiser output error defined below):

  | FP8 on | Denoiser call B200 / B300 | Denoiser output error | LPIPS vs `none` | PSNR vs `none` |
  | --- | --- | --- | --- | --- |
  | Query, key and value and gate and value GEMMs of all blocks | 39.9 / 37.4 ms | 2.1% | 0.038 | 29.7 dB |
  | Same, plus the single-block down projections (`fp8`) | 36.9 / 33.8 ms | 2.2% | 0.052 | 28.3 dB |
  | Same, plus the joint-block down projections | 36.3 / 33.5 ms | 2.3% | 0.062 | 27.3 dB |

Speed, size and quality, TensorRT 11.5.0.63, 768 x 768, 50 steps, guidance 3.5. Denoiser call and request as in
the precision table. Quality: 16 held-out prompts, mean (worst) AlexNet LPIPS and RGB PSNR against the `none`
bundle on the same GPU with the same initial noise. B200 and B300 give the same images within a build (LPIPS
0.000, PSNR 92 dB); two FP8 builds of the same recipe differ slightly (LPIPS 0.052 and 0.055 against `none`).

| GPU | Build | Denoiser plan | Bundle | Denoiser call | Request | Speedup | LPIPS vs `none` | PSNR vs `none` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B200 | `none` | 12.76 GiB | 15.41 GiB | 50.5 ms | 2.63 s | 1.00x | – | – |
| B200 | `fp8` | 9.09 GiB | 11.73 GiB | 36.6 ms | 1.93 s | 1.36x | 0.055 (0.18) | 27.8 (17.0) dB |
| B300 | `none` | 12.76 GiB | 15.41 GiB | 47.7 ms | 2.48 s | 1.00x | – | – |
| B300 | `fp8` | 9.09 GiB | 11.73 GiB | 34.1 ms | 1.80 s | 1.38x | 0.052 (0.18) | 28.3 (17.0) dB |

For comparison, the BF16 `none` images differ from the FP32 images by LPIPS 0.055 (worst 0.27) and PSNR 30.0 dB.
On 10 captured denoiser inputs (2 held-out prompts, steps 0, 10, 25, 40 and 49) the FP8 denoiser output differs
from the BF16 output by 2.2% relative L2 on average (6.3% at the last step), against 0.6% between BF16 and FP32
and 0.6% between the BF16 plan and the Diffusers BF16 transformer. No output is non-finite. The FP8 E2E case
builds the `none` bundle too and compares the two images from the same initial noise on the same GPU.

### NVFP4 study (not shipped)

NVFP4 (E2M1 weights with one e4m3 scale per 16 inputs, run-time block quantization of the activation with a static
global scale) on top of the FP8 recipe was measured with the same method. It is not shipped: the variant closest
to FP8 (NVFP4 gate and value GEMMs) is 1.07x faster per request than FP8 on both GPUs, but its LPIPS against
`none` is 2.19x (B200) to 2.28x (B300) the FP8 LPIPS of the same build, above the 2.2x limit for NVFP4; the other
variants lose more (up to 2.5x).

| NVFP4 on (rest as FP8) | Denoiser call B200 / B300 | Denoiser output error | LPIPS vs `none` | PSNR vs `none` |
| --- | --- | --- | --- | --- |
| – (`fp8`) | 36.6 / 34.1 ms | 2.2% | 0.052 to 0.055 | 27.8 to 28.3 dB |
| Gate and value GEMMs | 33.9 / 31.5 ms | – | 0.119 to 0.121 | 23.6 to 23.7 dB |
| Gate and value GEMMs and the single-block down projections | 32.8 / – ms | 4.7% | 0.133 | 23.1 dB |
| Gate and value GEMMs; joint-block down projections FP8 too | 33.5 / 30.9 ms | 4.5% | 0.122 | 23.6 dB |
| Gate and value GEMMs and all down projections | 32.4 / 29.5 ms | 5.0% | 0.125 | 23.3 dB |
| Gate and value GEMMs, without the down projections in FP8 | 37.6 / 34.8 ms | 4.4% | 0.122 | 23.5 dB |
