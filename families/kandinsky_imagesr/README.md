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
