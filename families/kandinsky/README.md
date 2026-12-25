# Kandinsky 2.1

This family builds unquantized TensorRT engines (fp16 by default) for the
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
