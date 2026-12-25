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
