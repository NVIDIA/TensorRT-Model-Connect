# LTX-2 synchronized audio and video

This family owns the joint `LTX2Pipeline` checkpoint layout, including Gemma 3
text encoding, both text connectors, the audiovisual denoiser, video decoding,
audio decoding and the stereo vocoder. It does not import another model family.
The initial testcase pins `Lightricks/LTX-2` revision
`64f65d09e0b76c96202b5bc09997673184cf9b5d` and the official Diffusers 0.37.0
implementation.

The native Task is `text_to_audio_video`. Its result owns RGB frames,
per-frame presentation timestamps, 24 kHz stereo audio and an explicit audio
clock origin. The generic `generate-video` CLI currently supports video-only
Tasks; use the public C/C++ audio-video SDK for this family to retain both
outputs. The family SDK consumers provide an executable complete-path example.

## Graph and precision boundaries

Five strongly typed TensorRT engines execute without Python inference:

| Engine | Inputs | Outputs |
| --- | --- | --- |
| `text.plan` | Int32 token IDs and attention mask | Normalized all-layer Gemma features |
| `connectors.plan` | Gemma features and token mask | Video/audio text context and binary mask |
| `joint.plan` | Packed video/audio latents, context and timestep | Both flow velocities |
| `video_decode.plan` | Packed normalized video latents | RGB frames in CTHW `[0,1]` |
| `audio_decode.plan` | Packed normalized audio latents | Stereo PCM in channel-major layout |

Public floating engine bindings are FP32. Text, connector and denoiser
parameters and hidden activations use BF16. Text and connector projections sum
short FP32 partial dot products and apply any bias before rounding to BF16.
TensorRT may store the promoted weights in these plans. Normalization,
attention probability arithmetic and fused activation interiors use FP32 where
the original operators require it. The codecs
load their original parameters and latent statistics directly in FP32. As in
the official pipeline, denormalized video latents round through BF16 before
the FP32 video decoder. Audio has no equivalent intermediate BF16 rounding.
TensorRT owns GPU lowering; the family uses no ATen inference plugins.

The builder exports mathematical graphs from the pinned upstream component
definitions. Family adapters make normalization, static positional geometry,
register compaction and dtype boundaries explicit. The independent reference
uses the official complete pipeline and imports none of these adapters.
The reference selects PyTorch's official math SDPA backend, which accumulates
BF16 attention in FP32; Gemma uses the official eager attention implementation.

## Build and execute

Prepare the checkout with `apps/devtoolkit`, selecting `family="ltx2"` so only
this family's optional dependencies are installed. Supply the canonical
Diffusers-format component weights from the pinned revision. Do not substitute
the distilled, FP8, FP4 or LoRA checkpoint variants.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=100-real \
  -DTRTMC_BUILD_TESTS=ON -DTRTMC_BUILD_EXAMPLES=OFF -DTRTMC_BUILD_SERVER=OFF
cmake --build build --parallel 8 --target \
  trtmc_backend_trt trtmc_model_ltx2 \
  test_ltx2_sdk_c test_ltx2_sdk_cpp test_ltx2_rng test_ltx2_tokenizer
```

Set the CUDA architecture to the actual executing GPU. From the checkout root,
build through the public Python API with `PYTHONPATH=core/builder:.`:

```python
from pathlib import Path
from tensorrt_model_connect import BuildRequest, build

build(
    BuildRequest(
        model_dir=Path("/path/to/pinned/LTX-2"),
        output_path=Path("ltx2.bundle"),
        family="ltx2",
        task="text_to_audio_video",
        precision="bf16",
        max_sequence_length=128,
        image_height=128,
        image_width=128,
        video_num_frames=9,
    )
)
```

The initial manifest uses one GPU, batch one, 128×128 pixels, nine frames,
24 FPS, 40 Euler steps, empty negative conditioning and CFG scale 4. The
text length must be a multiple of 128 because the connectors use 128 learned
registers. Graph shapes and the checkpoint's shifted Euler schedule are baked
into the bundle. Width/height are multiples of 32 and temporal size is `8*n+1`.

```bash
build/test_ltx2_sdk_cpp ltx2.bundle build output \
  "A red ball rolls across a wooden floor, making a soft rolling sound." 42
```

This writes `output.video.f32` (THWC), `output.audio.f32` (interleaved stereo)
and `output.json` (actual dimensions, rate, clocks and output counts). The C
consumer also loads and executes the same public Task. `seed` is an unsigned
32-bit value, default 42. The documented sampler uses NumPy's legacy MT19937
polar Gaussian sequence so its starting workload can be independently replayed.
`guidance_scale` defaults to 4; as upstream, CFG applies only above 1.
The connector and denoiser engines retain the upstream negative/positive
conditioning batch of two internally; the public Task accepts one prompt.

The initial native tokenizer accepts printable ASCII prompts, preserves
capitalization, punctuation and internal spaces, and trims surrounding spaces.
It rejects Unicode, control characters and special-token markup. It rejects
prompts beyond the bundle
token budget instead of silently truncating them. Image conditioning, two-stage
upscaling, streaming, quantization, multiple GPUs and batch execution are not
implemented by this slice. Other workloads are not established by the initial
testcase's evidence.

## Validate

```bash
export PYTHONPATH=core/builder:apps/benchmark:.
export TRTMC_LTX2_MODEL_DIR=/path/to/pinned/LTX-2
export TRTMC_NATIVE_BUILD_DIR="$PWD/build"
export TRTMC_RUNTIME_ROOT="$PWD/build"
export TRTMC_E2E_ARTIFACT_DIR="$PWD/validation-artifacts"

python -m tools.model_ci validate
python -m pytest families/ltx2/tests --e2e-model ltx2 -q
ctest --test-dir build -R '^test_ltx2_rng$' --output-on-failure
git diff --check
```

The direct E2E builds the real bundle, runs the official pipeline, validates
tokenizer and Euler schedule identity, invokes both public SDK consumers, and
compares complete video and stereo audio. Geometry, finite values, nontrivial
signals and synchronized clock metadata are required alongside numerical
limits. An explicitly selected E2E fails when a prerequisite is missing.

`TRTMC_LTX2_TRACE_DIR` enables local diagnostic capture and names a parent directory.
Each inference creates a private `run-*` subdirectory containing its tensors and
`trace.json`; concurrent runs never share capture files. Captures contain prompts
and model activations. Store and remove them according to your local data policy.
The current native profile uses an empty negative prompt.
