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
