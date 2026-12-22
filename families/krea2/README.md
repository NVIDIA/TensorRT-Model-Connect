# Krea 2 Turbo

The distilled `Krea2Pipeline` checkpoint produces a 1024 × 1024 RGB image
through `text_to_image`. The BF16 bundle holds the tapped Qwen3-VL prompt
encoder, the Krea velocity network, and the Qwen image decoder. The native
runtime handles the padded chat template, flow-matching Euler schedule,
latent layout, and image output.

The pinned E2E test shares the initial latent tensor between Diffusers and the
native CLI. Both paths encode the instruction, perform eight denoising steps,
and decode the resulting image. The test records both images, numeric
comparisons, seed, and input latents.

Source builds for Krea 2 require the ICU development libraries for `uc` and
`i18n` (`libicu-dev` on Ubuntu). Exporting the VAE attention requires PyTorch
2.8 or newer.

## Quantization

`quantization=fp8` and `quantization=nvfp4` (BF16 precision) quantize the
original checkpoint while the velocity network plan is built; no quantized
weights are stored. The default stays `none`. Only the 28 transformer blocks
change: the text encoder, the conditioning network (text fusion, time and
text projections), the final layer and the image decoder stay BF16.

- `fp8`: the eight projections of every block (`attn.to_q`, `to_k`, `to_v`,
  `to_gate`, `to_out.0`, `ff.gate`, `ff.up`, `ff.down`; 224 GEMMs) run as
  FP8 (e4m3) GEMMs with a per-tensor weight scale amax / 448 and a static
  activation scale from `fp8_activation_scales.json`. This is the layer list
  of the published FP8 export of the checkpoint, whose dynamic per-token
  activations TensorRT cannot build.
- `nvfp4`: the feed-forward (`ff.gate`, `ff.up`, `ff.down`) runs as NVFP4
  GEMMs (e2m1 weights in blocks of 16 with e4m3 block scales, dynamic block
  quantization of the activation with a global scale amax / (6 x 448)); the
  attention projections stay FP8 as above.

The activation maxima were calibrated once with `calibrate_fp8_scales.py`
(128 prompts, all eight steps, 1024 x 1024) and are keyed by the model config
`krea2-h6144-l28-i16384`; other configs are refused.

Measured with TensorRT 11.5, one 1024 x 1024 image, eight steps (prompt
encoder, 8 x conditioning and velocity network, image decoder; engines driven
from Python, median of 5):

| Build | B200 request | B300 request | Velocity plan |
|---|---|---|---|
| BF16 (default) | 991 ms | 813 ms | 22.7 GiB |
| FP8 | 638 ms (1.55x) | 594 ms (1.37x) | 11.3 GiB |
| NVFP4 | 539 ms (1.84x) | 559 ms (1.45x) | 7.9 GiB |

| Build | LPIPS vs Diffusers, B200 / B300 | LPIPS vs BF16 engine, B200 / B300 | PSNR vs Diffusers, B200 / B300 |
|---|---|---|---|
| BF16 (default) | 0.095 / 0.102 | - | 26.7 / 25.7 dB |
| FP8 | 0.151 / 0.155 | 0.158 / 0.140 | 22.3 / 22.4 dB |
| NVFP4 | 0.204 / 0.237 | 0.211 / 0.234 | 19.5 / 18.9 dB |

Quality: mean over 12 held-out prompts and seeds, the same initial latents
for every build. The 8-step distilled sampler moves the composition even for
the BF16 engine (LPIPS 0.095 against Diffusers BF16), so the numbers mostly
measure composition changes; the images keep their subject, style and text.
No non-finite value was seen.
