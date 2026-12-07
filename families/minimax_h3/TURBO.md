# MiniMax-H3 Turbo LoRA (experimental)

This opt-in variant builds native TensorRT or TensorRT-RTX graphs with an unmerged,
strength-1 Turbo LoRA. Generation runs in ModelConnect C++; Python is used only
for offline checkpoint preparation and engine construction. The original
non-Turbo workflows are unchanged.

The adapter is `larryvrh/MiniMax-H3-Turbo-Lora` v4 step 600. It uses eight
denoiser evaluations and separate video and audio schedules.

On standard TensorRT, `build-trt --turbo` builds the text-refiner and denoiser
attention from TensorRT matrix multiplies, reductions and loops. They visit
64-key tiles in reverse order, accumulate in FP32 and round the value weights
to BF16. The ModelConnect C++ sampler generates the seeded video and audio noise.
These bundles run with the ModelConnect H3 library and standard TensorRT/CUDA.

## Build

For the standard TensorRT BF16 T2VA/FL2VA build, use the original H3
Diffusers snapshot as the auxiliary checkpoint. The builder resolves the
pinned Comfy BF16 denoiser, text encoder and Larry v4 adapter listed below.

```bash
python -m tensorrt_model_connect minimax_h3 build-trt /path/to/h3-snapshot \
  --turbo --output turbo-bf16.bundle
trtmc generate-video turbo-bf16.bundle --runtime-root /path/to/runtime \
  --prompt "A dog running across a field" --width 1344 --height 768 \
  --num-frames 124 --num-steps 8 --guidance-scale 1 --seed 0 --output frames
```

The directory output contains RGB frames and a stereo WAV. Build a separate
ordinary H3 bundle with `build-trt --first-block-cache` to enable cached
denoising with its original schedule.

Follow the [MiniMax-H3 setup guide](../../website/docs/models-recipes/minimax-h3.md)
for the native runtime, TensorRT-RTX SDK and auxiliary checkpoint. Use separate
output paths for each base precision; existing bundles do not gain new engines
from a runtime update.

```powershell
python -m tensorrt_model_connect minimax_h3 build-rtx '<auxiliary-checkpoint>' `
  --output '<turbo-bf16.bundle>' `
  --turbo
```

This builds T2VA and FL2VA plans. To select the full INT8 ConvRot base, add
`--turbo-base-precision int8` and use a different output path.
Adapter factors and graph activations use BF16 for both bases. The base defaults to BF16.

The builder resolves the following public sources. File overrides are
`--turbo-transformer`, `--turbo-text-encoder`, and
`--turbo-lora`.

| Component | Repository / revision | File |
|---|---|---|
| BF16 base | `Comfy-Org/MiniMax-H3` / `7e75982b97cd5a41d2dcfa1904ee88d0686d6fd1` | `diffusion_models/minimax_h3_fl2va_bf16.safetensors` |
| INT8 base | `Comfy-Org/MiniMax-H3` / `4cc1d817b6184899b41293954329f576cb5ae86b` | `diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors` |
| BF16 text encoder | Same repository, BF16 revision above | `text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors` |
| Turbo adapter | `larryvrh/MiniMax-H3-Turbo-Lora` / `43a74557ac3f6539db8e0f2a959d03feb7a81480` | `minimax_h3_turbo_v4_step600_ema.safetensors` |

For experimental REF2VA, additionally supply
`--turbo-ref-transformer '<reference-checkpoint.safetensors>'`.
Use the distinct full REF2VA base from the same repository and matching
precision/revision above: `diffusion_models/minimax_h3_ref2va_bf16.safetensors`
or `diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors`. This optional
override is an existing local file, not an automatic reference-model download.
It adds genuine reference conditioning and REF denoiser engines; it does not
substitute the FL2VA model. Applying this adapter to REF2VA is experimental and
is not certified by the adapter author.

## Run

Use eight steps, guidance 1 and no FirstBlockCache. The same C++ entrypoint
selects the mode from the supplied inputs:

```powershell
$Prompt = Get-Content '<prompt.txt>' -Raw -Encoding utf8

# T2VA
trtmc.exe generate-video '<turbo.bundle>' --runtime-root '<runtime-bin>' `
  --prompt $Prompt --num-frames 124 --width 1344 --height 768 `
  --num-steps 8 --guidance-scale 1 --seed 42 `
  --runtime-cache '<turbo.rtxcache>' --output '<text-video.mp4>'

# FL2VA: one endpoint or both
trtmc.exe generate-video '<turbo.bundle>' --runtime-root '<runtime-bin>' `
  --prompt $Prompt --first-frame '<first.png>' --last-frame '<last.png>' `
  --num-frames 124 --width 1344 --height 768 --num-steps 8 `
  --guidance-scale 1 --seed 42 --output '<keyframe-video.mp4>'

# REF2VA: requires the optional reference-model engines
trtmc.exe generate-video '<turbo-ref.bundle>' --runtime-root '<runtime-bin>' `
  --prompt $Prompt --reference-image '<reference.png>' `
  --num-frames 124 --width 1344 --height 768 --num-steps 8 `
  --guidance-scale 1 --seed 42 --output '<reference-video.mp4>'
```

## Contract and limits

- Turbo uses dual-clock Euler sampling: eight forwards, nine sigma points,
  video shift 12, audio shift 3, and independent seeds `seed` / `seed + 1`.
  There is no separate CFG branch or Turbo super-resolution path.
- LoRA operates on the original activation and is never merged into the base.
  INT8 base projections use native quantized layers; the BF16 adapter branch
  does not consume ConvRot's rotated input.
- Prompts and video shapes remain dynamic. T2VA/FL2VA share a 2641-row text
  capacity, including image tokens. REF uses separate multimodal profiles;
  actual supported inputs remain bounded by bundle profiles and available memory.
- Native frame alignment is preserved. At 24 fps, 124 / 345 frames are
  5.167 / 14.375 seconds. Turbo also accepts 362 frames and a 1280x736 canvas;
  362 frames are 15.083 seconds. No silent crop, interpolation or frame duplication
  is performed to force an exact duration.
- Text weights come from the BF16 checkpoint; language computation and output
  bindings are FP32 through layer 50, with final conditioning rounded to BF16
  in C++. No chat template, final norm or output head is applied.
- Partitioned text, AdaLN and denoiser engines retain all model layers.
  REF text continuation engines use the same workspace policy as the first
  segment. Reserve storage for source checkpoints, staged plans and the bundle.
- Equal seeds do not imply bitwise equality with the author's runtime: noise
  rounding, decoder execution and conditioning precision can differ. CPU/mock
  tests establish contracts, not full-model accuracy or deployment qualification.

Rebuild the matching runtime and bundle together. Keep this variant experimental
until fresh packed-bundle generation and representative quality checks complete.
