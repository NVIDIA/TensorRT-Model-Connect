# Kandinsky ImageSR 2.0

The `kandinsky_imagesr` family builds
[kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
into strongly typed BF16 TensorRT engines with explicit FP32 precision
boundaries and exposes it through the `images_text_to_image_edit` Task for
deterministic one-step image super-resolution (`×1`, `×2`, and `×4`).

A bundle contains static-shape TensorRT engines for the 1024×1024 tile
pipeline: the FLUX `AutoencoderKL` encoder, the 50-block pre-baked
`KandinskyImageSRBakedTransformer3DModel` (partitioned into five 10-block
chunks), and the FLUX `AutoencoderKL` decoder. A single bundle handles RGB
inputs within the runtime safety bounds (`<= 16,384` pixels per side, padded
output `<= 64 Mi` pixels, and `<= 1,024` tiles; higher `upscale_factor` or
`overlap` reduces the maximum input dimensions that fit), upscale factors
(`1`, `2`, `4`), creativity presets (`0` through `8`), explicit baked flow
timesteps (`one_step_t`), and tile overlap fractions (`[0, 1)`) using
boundary-aware Hanning window blending.

## Runtime Contract

- Task: `images_text_to_image_edit`
- Inputs: one contiguous RGB HWC image (`uint8` or `float32` in `[0, 1]`),
  empty `prompt`, and empty `initial_latents`
- Limits: input height and width each in `[1, 16384]`, padded output area
  `<= 67,108,864` pixels (`64 Mi`), and planned tile count `<= 1,024` (both
  depend on `upscale_factor` and `overlap`)
- Config fields:
  - `upscale_factor` (`int64`, default `4`): one of the bundle's declared
    upscale factors (`1`, `2`, `4`)
  - `creativity` (`int64`, optional, `0..8`): calibrated strength preset,
    mutually exclusive with `one_step_t`
  - `one_step_t` (`float64`, optional): explicit baked timestep from the
    checkpoint's `baked_timesteps`, mutually exclusive with `creativity`
  - `overlap` (`float64`, default `0.25`): low-resolution tile overlap fraction
    in `[0, 1)`

## Build and Run

```sh
trtmc build kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision 124c46dec91d01085e2f13cb791bb8ca04ff5722 \
  --precision bf16 -o kandinsky_imagesr.bundle

trtmc generate-image kandinsky_imagesr.bundle \
  --task images_text_to_image_edit \
  --prompt '' --image lowres.png \
  --set upscale_factor=4 --set creativity=4 \
  --output upscaled.png
```

Bundle trust boundary: serialized TensorRT `.plan` sections contain executable
GPU code; follow the
[Model Connect trust boundary](https://nvidia.github.io/TensorRT-Model-Connect/getting-started/project-overview/#trust-boundary)
and
[TensorRT security guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/security.html),
loading only bundles built locally or verified from a trusted source.
`trtmc_create_family` validates the bundle header, section table,
`runtime.json`, and `trtmc.provenance.json` before delegating engine plan
loading to `IBackend::create_module`.

For pre-staged offline E2E runs (`tools/community_gpu_ci.py` or local offline
validation), set `TRTMC_REFERENCE_SOURCE_DIR` to the checked-out upstream
reference repository declared in `tests/reference-source.json`
(`kandinskylab/kandinsky-image-sr` @ `908daa1a26cf942b1ecb06a0b02cab5776e39bb6`).
`TRTMC_KANDINSKY_IMAGESR_MODEL_DIR` may point to a local snapshot directory of
`kandinskylab/Kandinsky-ImageSR-2.0` (`124c46dec91d01085e2f13cb791bb8ca04ff5722`);
the test harness verifies the checkpoint schema and records `local_override` in
the E2E evidence.

Test media fixtures in `tests/data/` are documented in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md). Upstream component licenses
(MIT for the Kandinsky-ImageSR-2.0 transformer and pipeline; Apache-2.0 for
the FLUX.1-schnell `AutoencoderKL` VAE) are listed in [NOTICE](NOTICE).

## FP8 Quantization

`--quantization fp8` (with `--precision bf16`) runs the query, key, value and
both feed-forward projections of the 50 DiT blocks (250 GEMMs) in FP8 W8A8.
No FP8 checkpoint of Kandinsky ImageSR 2.0 that TensorRT can use is published
(the upstream GGUF and ConvRot exports are ComfyUI formats), so the build
quantizes the BF16 weights itself: per-tensor e4m3 weights with
`weight_scale = amax / 448` and a static per-tensor activation scale from
`fp8_activation_scales.json`. The attention output projection stays BF16
(TensorRT 11.5 cannot build an FP8 Quantize after the fused attention), as do
the patch embedding, final layer, modulation, norms, attention and the VAE.
`calibrate_scales.py` makes the scales from the upstream BF16 pipeline over
64 COCO val2017 tiles (`amax / 448`); the build refuses another checkpoint.

TensorRT 11.5, one 1024×1024 output tile (VAE encode, 50 DiT blocks, VAE
decode), CUDA graph, 16 other photos (not used for calibration), compared
with the upstream BF16 PyTorch pipeline:

| | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| DiT time | 58.1 ms | 50.2 ms (1.16x) | 52.1 ms | 47.1 ms (1.10x) |
| Tile time | 144.7 ms | 137.4 ms (1.05x) | 137.0 ms | 132.1 ms (1.04x) |
| DiT plans | 7,587 MiB | 4,157 MiB | 7,586 MiB | 4,157 MiB |
| PSNR | 55.2 dB | 46.4 dB | 55.2 dB | 46.4 dB |
| LPIPS (AlexNet) mean / max | 0.0004 / 0.0012 | 0.0039 / 0.011 | 0.0004 / 0.0012 | 0.0039 / 0.011 |

The layer report of every 10-block DiT plan shows 30 FP8 GEMMs (TensorRT
merges query, key and value into one GEMM per block). NVFP4 was measured
and is not offered (B200): NVFP4 `feed_forward.in_layer` with the rest FP8
gives LPIPS 0.0102 (2.6x FP8) at 50.7 ms DiT (FP8 in the same run: 50.3 ms); both
feed-forward projections in NVFP4 give LPIPS 0.0138 (3.5x) at 50.3 ms.

The FP8 E2E manifest (`kandinsky-imagesr-2-0-fp8.json`) tightens the bounds
against the upstream pipeline (BF16 and FP8 measured on B200 and B300):

| Case | Bound | BF16 | FP8 | FP8, scales x0.3 |
|---|---|---|---|---|
| x4, one tile | PSNR >= 32.5 dB, mean abs error <= 3.4, cosine >= 0.9989 | 37.2 dB | 34.5 dB, 2.58, 0.99930 | 30.8 dB, 4.32, 0.99836 |
| x2, tiled | PSNR >= 37.0 dB, mean abs error <= 2.0, cosine >= 0.9996 | 43.3 dB | 39.4 dB, 1.43, 0.99978 | 34.6 dB, 2.63, 0.99934 |

With every activation scale multiplied by 0.3 or 0.1 both cases fail.
