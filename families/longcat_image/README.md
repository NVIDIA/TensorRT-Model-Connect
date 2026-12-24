# LongCat-Image-Edit

LongCat-Image-Edit is a single-image, instruction-guided image editor. This family
owns the Qwen2.5-VL conditioning encoders, the LongCat transformer, the FLUX-style
VAE encoder and decoder, and flow-matching sampling.

The [meituan-longcat/LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit)
checkpoint builds as BF16 with the TensorRT backend. The primary Task is
`images_text_to_image_edit`. A bundle has a fixed near-megapixel output profile,
1024 × 1024 by default. Supply one RGB source image whose aspect ratio resolves
to that profile under LongCat's near-megapixel resize. The Task accepts an optional
float32 replay in packed `[height / 16 × width / 16, 64]` layout. Float input
images use RGB values in [0, 1] and are quantized to uint8 for PIL-compatible
preprocessing.

Build and run from a locally cached checkpoint:

```sh
trtmc build /path/to/snapshot --precision bf16 -o longcat-edit.bundle
trtmc generate-image longcat-edit.bundle --image cat.png \
  --prompt "Turn the cat into a dog." --output dog.png
```

The denoiser runs twice per sampling step and takes almost all of the request
time, so its plan builds at TensorRT builder optimization level 3; the other
plans build at level 1. With TensorRT 11.5 and a 1024 × 1024 edit (50 steps,
guidance 4.5) level 3 makes the denoiser 1.08x faster on B200 (137.8 to
127.2 ms per call) and 1.05x on B300 (100.4 to 95.6 ms), with the same images
as level 1. Building the denoiser plan takes longer (about 2 to 6.5 minutes).

For instructions that contain literal image text, enclose the target text in
quotes. The family tokenizes quoted spans character by character, matching the
checkpoint's prompt encoder.

The E2E case replays the same initial latents through the public native Task
and the official Diffusers pipeline. It compares the edited images and records
the original source image and both outputs.

## Quantization

`--quantization fp8` and `--quantization nvfp4` quantize the denoiser of a BF16 bundle at build time; the
Qwen2.5-VL encoders and the VAE stay BF16. The default `none` builds exactly as before. NVFP4 needs a
Blackwell GPU.

```sh
trtmc build /path/to/snapshot --precision bf16 --quantization fp8 -o longcat-edit-fp8.bundle
trtmc build /path/to/snapshot --precision bf16 --quantization nvfp4 -o longcat-edit-nvfp4.bundle
```

No FP8 or NVFP4 checkpoint of LongCat-Image-Edit is published, so the BF16 checkpoint is quantized while
the plan is built (`quantization.py`); FP8 and FP4 weights are never stored.

| Denoiser part | `fp8` | `nvfp4` |
| --- | --- | --- |
| Query, key, value and both feed-forward projections of the image and text streams of the 10 dual blocks; query, key, value and the MLP half of `proj_out` of the 20 single blocks | FP8 W8A8 | FP8 W8A8 |
| `proj_mlp` of the 20 single blocks | FP8 W8A8 | NVFP4 W4A4 |
| Attention output projections (`to_out.0`, `to_add_out`, the attention half of `proj_out`) | BF16 | BF16 |
| Input, time and modulation projections, output layer, norms, attention | BF16 | BF16 |

- FP8: per-tensor e4m3 weights with scale `amax / 448`, static per-tensor activation scales.
- NVFP4: E2M1 weights with one e4m3 scale per 16 inputs and `weight_scale_2 = amax / (6 x 448)` per tensor;
  the activation is block-quantized at run time (`add_dynamic_quantize`, block 16) with a static global
  scale equal to the FP8 activation scale divided by 6. Running all feed-forward projections as NVFP4
  was 1.04x faster again on B300, but its images were only 24.1 dB from `none` (LPIPS 0.108), close to
  an FP8 build with every activation scale x0.3 (23.0 dB).
- Activation scales: `fp8_activation_scales.json`, the maximum of `|input|` of each projection over all
  50 steps and both guidance branches of 16 edits of `huggingface/documentation-images` pictures at
  1024 x 1024 (guidance 4.5), divided by 448 (`calibrate_fp8_scales.py`, a developer script). No
  projection is above 20x the median of its kind. The file is keyed by the model config; another config
  raises and names the calibration script.
- The single-block `proj_out` reads `[attention output, MLP output]`. With TensorRT 11.5 a Quantize on the
  fused attention output fails to build, so the projection is split by input columns and only its MLP
  half is quantized. The attention output projections stay BF16 for the same reason.

Speed, size and quality, TensorRT 11.5.0.63, all denoiser plans at optimization level 3, 1024 x 1024,
50 steps, guidance 4.5. Denoiser call: median GPU time. Edit: the full request (vision and text encoders,
VAE encoder, 100 denoiser calls, VAE decoder). Quality: 9 held-out edits, mean PSNR and LPIPS (AlexNet)
against the `none` bundle on the same GPU with the same initial latents, and mean PSNR against Diffusers.

| GPU | Build | Denoiser plan | Bundle | Denoiser call | Edit | Speedup | PSNR vs `none` | LPIPS vs `none` | PSNR vs Diffusers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B200 | `none` | 11.70 GiB | 30.10 GiB | 127.2 ms | 13.28 s | 1.00x | – | – | 30.06 dB |
| B200 | `fp8` | 7.83 GiB | 26.25 GiB | 81.7 ms | 8.68 s | 1.53x | 30.98 dB | 0.030 | 28.64 dB |
| B200 | `nvfp4` | 7.53 GiB | 25.95 GiB | 78.7 ms | 8.40 s | 1.58x | 28.04 dB | 0.055 | 27.34 dB |
| B300 | `none` | 11.70 GiB | 30.10 GiB | 95.6 ms | 9.84 s | 1.00x | – | – | 30.38 dB |
| B300 | `fp8` | 7.83 GiB | 26.25 GiB | 71.3 ms | 7.42 s | 1.33x | 31.45 dB | 0.031 | 28.64 dB |
| B300 | `nvfp4` | 7.53 GiB | 25.95 GiB | 68.3 ms | 7.18 s | 1.37x | 28.58 dB | 0.053 | 27.03 dB |

A quantized denoiser plan builds in about 3.5 (B200) to 5 (B300) minutes. The quantized E2E cases also
build the `none` bundle and compare the two images from the same replay on the same GPU.
