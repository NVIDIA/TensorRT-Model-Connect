# Kandinsky 2.1

This family builds TensorRT engines (fp16 by default, optionally with an FP8 UNet) for the
[kandinsky-community/kandinsky-2-1](https://huggingface.co/kandinsky-community/kandinsky-2-1)
decoder and the corresponding official Kandinsky 2.1 prior. The bundle serves
the `text_to_image` Task on one GPU. A build fixes the image dimensions, which
default to 512 by 512. Each dimension must be a multiple of 64 in [64, 768].

The builder uses the decoder's safetensors files and the pinned
[kandinsky-community/kandinsky-2-1-prior](https://huggingface.co/kandinsky-community/kandinsky-2-1-prior)
snapshot. For offline builds, cache both snapshots at the revisions named in
`tests/manifests/kandinsky-2-1.json` and set `HF_HUB_OFFLINE=1`.

The runtime accepts up to 4096 UTF-8 bytes each for the prompt and optional
`negative_prompt`. Each tokenizer then truncates to its 77-token input window.
The runtime also accepts an optional FP32 decoder latent in
`[4, height / 8, width / 8]` layout. The seed drives the prior and, when no
decoder latent is provided, the decoder's initial sample. The prior defaults
to 25 UnCLIP steps and the decoder to 50 DDIM steps.

## Precision

`--precision fp16` (default) runs the decoder UNet and the MoVQ decoder in fp16. Engine inputs and outputs stay FP32, and LayerNorm, GroupNorm and the timestep sinusoid compute in FP32. The prior, both text encoders and the zero-image CLIP encoder stay FP32: an fp16 prior moved the image embedding enough to change the images (LPIPS 0.021 to 0.035 against FP32). `--precision fp32` builds every engine in FP32.

Measured with TensorRT 11.5 at 512 by 512 (25 prior steps and 50 decoder steps with guidance 4, so 50 prior calls and 100 UNet calls per image):

| GPU | Precision | UNet call (ms) | MoVQ (ms) | Prior call (ms) | Image (ms) |
|---|---|---|---|---|---|
| B200 | fp32 | 28.13 | 36.58 | 7.34 | 3233 |
| B200 | fp16 | 3.94 | 4.44 | 7.32 | 782 (4.1x) |
| B300 | fp32 | 27.42 | 35.45 | 7.10 | 3149 |
| B300 | fp16 | 3.73 | 4.38 | 7.20 | 754 (4.2x) |

The UNet plan shrinks from 6825 MiB to 2349 MiB. On 16 held-out Parti prompts, fp16 images match the Diffusers FP32 pipeline (same prior noise and decoder latents) with PSNR 49.2 dB mean, 31.5 dB worst, and LPIPS 0.0018 mean, 0.019 worst on B200 (48.6 dB, 33.0 dB, 0.0017 and 0.015 on B300). No output was non-finite. The premerge fp16 E2E cases require 45 dB PSNR against the Diffusers FP32 pipeline (measured 53 to 65 dB).

## Quantization

`--quantization fp8` (with the default `--precision fp16`) quantizes the decoder UNet at build time from the original checkpoint; no FP8 checkpoint is needed. The default stays `--quantization none`.

| Part | FP8 | Stays as in fp16 |
|---|---|---|
| UNet | `conv1` of every resnet block, including the down- and upsampling blocks (36 convolutions) | `conv2`, `conv_in`, `conv_out`, `conv_shortcut`, every linear layer, attention, LayerNorm and GroupNorm (FP32) |
| Prior, text encoders, MoVQ | – | all |

Weights use one scale per tensor (`max(abs(weight)) / 448`). Each FP8 convolution input has a static per-tensor scale from `fp8_activation_scales.json`, made once by `calibrate_fp8_scales.py` from the max of the input over 128 Parti prompts through the official prior and the 50-step Diffusers FP32 decoder at 512 by 512. Other image sizes are refused with `--quantization fp8`. Users do not run calibration.

Measured with TensorRT 11.5 at 512 by 512, 25 prior steps and 50 decoder steps:

| GPU | Build | UNet call (ms) | Image (ms) | Speed vs fp16 |
|---|---|---|---|---|
| B200 | fp16 | 3.94 | 782 | 1.00x |
| B200 | fp16 + FP8 | 3.60 | 748 | 1.05x (UNet 1.09x) |
| B300 | fp16 | 3.73 | 754 | 1.00x |
| B300 | fp16 + FP8 | 3.39 | 722 | 1.04x (UNet 1.10x) |

The UNet plan shrinks from 2349 MiB to 1853 MiB. On 16 held-out Parti prompts, FP8 images differ from the fp16 build by LPIPS 0.033 mean, 0.16 worst, and PSNR 31.8 dB mean (both GPUs); fp16 against the FP32 reference gives LPIPS 0.002. The same FP8 build differs between B200 and B300 by PSNR 41.4 dB mean (fp16: 52.3 dB). No output was non-finite. The FP32 prior takes about half of the fp16 image time, so the UNet gain is small per image.

The premerge FP8 E2E cases require 36 dB (red apple) and 43 dB (green plate) PSNR against the Diffusers FP32 pipeline; with every activation scale multiplied by 0.3 or 0.1 they fail.
