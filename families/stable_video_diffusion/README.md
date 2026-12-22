# Stable Video Diffusion

Image-to-video with `stabilityai/stable-video-diffusion-img2vid-xt` (task
`initial_image_text_to_video`). The bundle holds four engines: the CLIP image
encoder, the VAE image encoder, the spatio-temporal UNet for the
classifier-free-guidance pair and the temporal VAE decoder. `fp16` is the
default precision; every linear and convolution layer of an `fp16` build
accumulates in FP32 (see `graph.py`).

## Quantization

`--precision fp16 --quantization fp8` builds part of the UNet in FP8; the image
encoder, the VAE and the other UNet layers stay as in the `fp16` build. The
default stays `--quantization none`.

```bash
trtmc build stabilityai/stable-video-diffusion-img2vid-xt -o svd-xt-fp8.bundle \
  --precision fp16 --quantization fp8
```

No FP8 checkpoint of the model is published, so the original weights are
quantized at build time: one scale per weight, `amax / 448`; FP8 weights are
never stored. Each quantized layer input has a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py`
(max statistic, FP32 pipeline, 16 COCO photos at 576 x 1024 x 25 and 8 at
320 x 576 x 14, all 25 steps). Only the img2vid-xt UNet config is calibrated;
other configs are refused.

Quantized (130 layers): the temporal residual convolutions, the down- and
upsampling convolutions, the second linear layer of each spatial feed-forward
and both linear layers of each temporal feed-forward (`ff_in` and `ff`).
Kept as in the `fp16` build:

| Layers | Why |
|---|---|
| Spatial self-attention q/k/v | FP8 here alone gives most of the video error |
| Spatial residual convolutions, transformer input/output projections, first spatial feed-forward layer, temporal self-attention q/k/v | Each adds visible error; together they double it for about 10% more speed |
| Self-attention output projections | TensorRT 11.5 finds no implementation for an FP8 Quantize after its fused attention |
| Cross-attention, first and last convolutions, 1x1 skip convolutions, time / frame-position / added-time embeddings | Small or sensitive layers, no speed gain |

Speed with TensorRT 11.5.0.63, 576 x 1024, 25 frames, 25 steps (median):

| Build | UNet call B200 | UNet call B300 | Request B200 | Request B300 | UNet plan | Bundle |
|---|---|---|---|---|---|---|
| fp16 (default) | 498 ms | 420 ms | 15.7 s | 14.9 s | 4.08 GiB | 6.88 GiB |
| fp16 + FP8 | 400 ms (1.24x) | 359 ms (1.17x) | 13.8 s (1.14x) | 13.2 s (1.12x) | 2.94 GiB | 5.74 GiB |

Quality on 8 held-out COCO photos (not used for calibration), the same noise,
576 x 1024 x 25, against the FP32 diffusers pipeline:

| Build | LPIPS B200 / B300 | PSNR B200 / B300 |
|---|---|---|
| fp16 (default) | 0.011 / 0.010 | 38.6 / 38.4 dB |
| fp16 + FP8 | 0.061 / 0.054 (max 0.13) | 28.4 / 28.8 dB |

No output is non-finite. The videos keep the content and motion of the FP16
build; the FP8 differences are small changes of texture and motion detail that
grow over the 25 sampler steps.
