# SkyReels V2 text-to-video

The `skyreels_v2` family implements
[SkyReels-V2-T2V-14B-720P-Diffusers](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P-Diffusers)
through the `text_to_video` Task. The bundle contains a BF16 UMT5 encoder and
denoiser and FP32 causal VAE decoders. The family runs on one GPU and uses
UniPC flow shift 8 and 24 fps.

The native build uses the TVM-FFI BYOK bridge and cuDNN 9.13 or newer
for the denoiser's fused attention.
CMake accepts a system cuDNN installation or the cuDNN package in the build's
Python environment. Keep the same cuDNN library available to the runtime.
For a source build, include the native build directory in `CMAKE_PREFIX_PATH`
when building a bundle.

Build the bundle with a fixed size. The width and height are multiples of 16
and the frame count is one plus a multiple of four, up to 1280 × 720 and 121
frames. The CLI accepts `--num-steps`, `--seed`, `--guidance-scale` and
`--negative-prompt`. A replay file consists of little-endian float32 latents
in CTHW order. The width and height are divided by eight, and latent time is
`(frames - 1) / 4 + 1`.

```bash
trtmc generate-video model.bundle --prompt "A red train rolls across a sunny table." --output frames
```

The native prompt contract covers printable ASCII, a subset of Latin-1, basic
Han characters and common Chinese punctuation, plus Unicode whitespace,
fullwidth ASCII and common HTML entities. Supply normalized text. Unsupported
entities, decomposed accents and text requiring encoding repair raise an error.

For the direct offline reference test, configure with `TRTMC_BUILD_TESTS=ON`
and build the native CLI, backend, family and tokenizer helper. Use the pinned
checkpoint from the testcase manifest in the local Hugging Face cache.

```bash
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_skyreels_v2 test_skyreels_tokenizer
TRTMC_BINARY="$PWD/build/trtmc" TRTMC_RUNTIME_ROOT="$PWD/build" \
TRTMC_NATIVE_BUILD_DIR="$PWD/build" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m pytest -q families/skyreels_v2/tests/test_e2e.py --e2e-testcase skyreels-v2-t2v-14b-720p-l0
```

## FP8 quantization

`--quantization fp8` (with `--precision bf16`) quantizes the denoiser while the bundle is built.
No FP8 or NVFP4 checkpoint of SkyReels V2 exists, so the build quantizes the original weights and
calibrates the activation scales itself; nothing computed from the checkpoint is stored in this
repository. The default stays `--quantization none`.

```bash
trtmc build Skywork/SkyReels-V2-T2V-14B-720P-Diffusers --precision bf16 --quantization fp8 \
  --image-width 672 --image-height 384 --video-num-frames 17 -o skyreels-fp8.bundle
```

- FP8 GEMMs (W8A8, 320 per denoiser): in each of the 40 blocks the self-attention `to_q`, `to_k`,
  `to_v` and `to_out.0`, the cross-attention `to_q` and `to_out.0` and both feed-forward
  projections. Weights: FP8 e4m3 with one scale per output channel, `max(abs(row)) / 448`.
  Activations: one static scale per GEMM input (q/k/v share one), `max(abs(input)) / 448`.
- Calibration: the Diffusers BF16 pipeline denoises the 8 prompts in `quantization.py` (30 UniPC
  steps, flow shift 8, guidance 6, both guidance halves) at 672 × 384 × 17 with forward pre-hooks
  on the transformer. It needs a CUDA GPU and adds about 3 minutes to the build. A scale above 20
  times the median of its kind keeps that GEMM BF16 (none for this checkpoint).
- BF16: the cross-attention key and value (512 text rows), the patch embedding, the condition
  embedders, the modulation, norms, attention, the output projection, the UMT5 encoder and the
  VAE decoders.

TensorRT 11.5.0.63, native CLI, 30 steps, guidance 6, BF16 bundle vs FP8 bundle on the same GPU
(time of `generate-video` without loading the bundle):

| Size | GPU | BF16 | FP8 | Speed |
|---|---|---|---|---|
| 672 × 384 × 17 | B200 | 10.97 s | 7.41 s | 1.48x |
| 672 × 384 × 17 | B300 | 10.30 s | 7.03 s | 1.47x |
| 1280 × 720 × 33 | B200 | 100.4 s | 78.3 s | 1.28x |

The bundle shrinks from 38.0 to 26.7 GiB (denoiser plan 26.8 to 15.6 GiB). Attention is not
quantized, so the gain drops as the video gets longer: at 1280 × 720 × 33 attention takes about
half of the BF16 denoiser time.

Quality: 6 held-out prompts at 672 × 384 × 17 (seeds 100 to 105, 30 steps), video against the
Diffusers BF16 pipeline from the same initial latents; LPIPS (AlexNet) and PSNR per frame:

| GPU | BF16 bundle LPIPS / PSNR | FP8 bundle LPIPS (max) / PSNR |
|---|---|---|
| B200 | 0.055 / 27.8 dB | 0.122 (0.184) / 23.4 dB |
| B300 | 0.065 / 28.0 dB | 0.117 (0.177) / 23.7 dB |

FP8 videos keep the scene, layout, colors and motion; fine texture and small details change.
At 1280 × 720 × 33 (B200, 3 prompts) the FP8 videos are at LPIPS 0.21 (PSNR 19.4 dB) from the
BF16 bundle (BF16 bundle vs Diffusers: LPIPS 0.116, PSNR 24.4 dB). Calibrating at that size instead gave the
same distance (0.21), so the fixed calibration size is kept.

Measured and not used:

| Variant (672 × 384 × 17) | Request B200 | LPIPS vs Diffusers, B200 |
|---|---|---|
| Same GEMMs, one weight scale per tensor | 7.47 s | 0.167 (max 0.311) |
| Per-tensor weights, blocks 0, 1, 38 and 39 BF16 | - | 0.174 (max 0.274) |
| FP8 weights only (W8A16, per output channel) | 10.88 s (1.01x) | 0.111 (max 0.249) |

On B300 with per-tensor weight scales, feed-forward only gave LPIPS 0.119 at 1.21x per denoiser
call, q/k/v and feed-forward 0.193 at 1.39x.

### NVFP4

`--quantization nvfp4` (with `--precision bf16`, Blackwell GPUs only) builds both feed-forward
projections of the 40 blocks (80 GEMMs) as NVFP4 W4A4 GEMMs and the other 240 projections as in
the FP8 build, from the same build-time calibration. Weights: E2M1 values with one e4m3 scale per
16 inputs and one `amax / (6 × 448)` per tensor. Activations: dynamic block-16 FP4 quantization
with the static global scale `amax / (6 × 448)`.

NVFP4 is a little faster than FP8 and loses clearly more detail. 672 × 384 × 17, 30 steps, same
6 held-out prompts, FP8 and NVFP4 bundles on the same GPU:

| GPU | FP8 request | NVFP4 request | Speed vs FP8 | FP8 LPIPS (max) / PSNR | NVFP4 LPIPS (max) / PSNR |
|---|---|---|---|---|---|
| B200 | 7.29 s | 6.76 s | 1.08x | 0.122 (0.184) / 23.4 dB | 0.208 (0.263) / 20.0 dB |
| B300 | 7.03 s | 6.48 s | 1.08x | 0.117 (0.177) / 23.7 dB | 0.230 (0.301) / 19.5 dB |

LPIPS is against the Diffusers BF16 pipeline (BF16 bundle: 0.055 on B200, 0.065 on B300). The
NVFP4 and FP8 videos differ by LPIPS 0.20 to 0.21. The bundle shrinks from 26.7 GiB (FP8) to
24.4 GiB. Use FP8 unless the extra speed matters more than the detail.
