# JoyAI Echo 1.5

This family builds `jdopensource/JoyAI-Echo` revision
`d5a781ef08adb1f84748431ff5366de6e320d62d`, using the complete merged
`echo15_full_dmd` BF16 release and lossless FP32 execution. Put the companion
`google/gemma-3-12b-it` revision `96b6f1eccf38110c56df3a15bffe176da04bfd80`
under `gemma/` in the model directory. The component configuration directories
and `modular_model_index.json` also come from the pinned Echo release.

The `text_to_audio_video` Task takes a nonempty printable ASCII caption and
accepts tabs, line feeds, carriage returns, and ordinary angle brackets. It returns
nine 256×256 RGB frames at 25 fps with synchronized interleaved stereo audio
at 48 kHz. The first video frame and first audio sample have timestamp zero.
The published causal audio decoder emits 15,840 samples per channel; the
media wrapper pads 1,440 zeros to match the nine-frame duration exactly.
Video RoPE retains the source wrapper's internal 24 fps coordinates.

The complete 48-layer Gemma backbone, all 49 hidden states, both text
connectors, all 48 audiovisual transformer blocks, both causal VAEs, and the
BWE vocoder are included. Engines load in sequence. TensorRT owns every GPU
operation; CPU orchestration handles tokenization, noise, DMD updates and
output layout. Building requires substantial host memory and disk space for
the full FP32 plans and temporary graphs.

Runtime configuration accepts `seed` (uint32, default zero). The eight-step
DMD schedule is fixed. One continuous SplitMix64/scalar Box–Muller stream
draws initial video then audio noise, followed by seven video/audio refresh
pairs. The final zero-sigma step returns the predicted clean sample directly.
Captions are trimmed, tokenized with BOS, truncated to 1,024 tokens and left
padded. Tokenizer control spellings, other sizes/frame counts, references,
guidance, other step counts, batching, parallelism and KV caches are unsupported.

The two full native SDK tests compare all frames and audio samples with the
unchanged published source pipeline at revision
`463bfcf7db336b948ee9d56b378134891abf0a5d`. Set
`TRTMC_REFERENCE_SOURCE_DIR` to that checkout and `TRTMC_JOY_ECHO_MODEL_DIR`
to the checkpoint directory. Set `TRTMC_RUNTIME_ROOT` to the runtime library
directory. Set `TRTMC_NATIVE_BUILD_DIR` if the SDK test executable is in a
different directory.

The bundle exporter searches the directories in `CMAKE_PREFIX_PATH`, the
active Python prefix, and the installed wheel's `bin` directory for
`libtrtmc_model_joy_echo.so` to register the FP32 kernels used by the text
encoder and denoiser. For a source build, install `requirements/base.txt` and
use a CUDA-enabled PyTorch distribution so CMake can locate the CUTLASS and
PyTorch CUDA headers. Add the directory containing the built library to
`CMAKE_PREFIX_PATH` before exporting a bundle or running the E2E tests. When
the library is in `TRTMC_RUNTIME_ROOT`, prepend that directory as shown below.

```bash
export CMAKE_PREFIX_PATH="$TRTMC_RUNTIME_ROOT${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
```

Prepare the isolated publisher environment with
`MODEL=joy_echo python -m tools.ci pipeline setup`. This command first installs
and verifies the cached native wheel or the single compatible wheel in `dist/`.
If you need to build that wheel, run `python -m tools.ci pipeline package` first.

For a source-only build, install `families/joy_echo/tests/requirements.txt` in a
separate Python environment with CUDA-enabled PyTorch. Set
`TRTMC_JOY_ECHO_REFERENCE_PYTHON` to that environment's Python executable.
The publisher environment uses Transformers 4.57.6. The SDK uses Transformers 5.2.0.
Run `python -m pytest families/joy_echo/tests/test_e2e.py --e2e-model joy_echo`.
Install the family requirements in the wheel environment to supply the cuBLAS
version used by the published FP32 reference. The native library prefers that
cuBLAS build over the CUDA toolkit copy because their GEMM accumulation orders
can differ.
The reference changes only the random-number
provider to replay the documented stream, checking every draw's shape and
dtype. Video gates require maximum error 0.002, mean absolute error 0.001 and
PSNR ≥45 dB. Audio gates require maximum error 0.002 and SNR ≥45 dB, with exact
duration, channel layout, sample rate and timing.
