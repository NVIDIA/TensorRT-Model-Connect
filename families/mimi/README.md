# Mimi

This family builds the decoder half of the Mimi neural audio codec
(`kyutai/mimi` in the manifest) for `audio_codebook_tokens_to_audio`: codec
tokens (32 codebooks at 12.5 frames per second, 1 to 125 frames) to 24 kHz mono
PCM, as one FP32 TensorRT engine at batch 1. The engine holds the codebook
lookups (1 semantic and 31 acoustic residual codebooks of 2048 entries), the 2x
upsampling, the 8-layer causal transformer (width 512, sliding window 250) and
the SEANet convolutional decoder. The encoder (audio to tokens) is not built.
The manifest builds 25 frames (2 seconds of audio).

## Build and run

```bash
python -m pip install -r families/mimi/requirements.txt
export PYTHONPATH=core/builder:apps/benchmark:.
python -m tensorrt_model_connect build kyutai/mimi \
  --revision 89091b3e466eb6a9d11e537bf26b144f194978f7 \
  --precision fp32 --max-sequence-length 25 --output mimi.bundle
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON
cmake --build build --parallel 8 --target \
  trtmc_backend_trt trtmc_model_mimi test_mimi_runtime
```

Applications call the public `trtmc::AudioCodebookTokensToAudio` Task
(`trtmc/audio.hpp`). `families/mimi/tests/cpp/test_runtime.cpp` is a minimal
consumer: it reads codebook-major little-endian int32 tokens (32 x frames) and
writes float32 PCM.

```bash
build/test_mimi_runtime mimi.bundle "$PWD/build" codes.i32 audio.f32 25
```

## Validate

The E2E encodes 2 seconds of LibriSpeech speech (resampled to 24 kHz, gains 1.0
and 0.25) with the transformers `MimiModel` to get real tokens, decodes them
with the engine and with PyTorch FP32 (TF32 off), and requires a maximum
absolute error of at most 1e-4 and an SNR of at least 60 dB. The checkpoint
comes from the Hugging Face cache at the pinned revision, or from
`TRTMC_MIMI_MODEL_DIR`.

```bash
export TRTMC_RUNTIME_ROOT="$PWD/build"
export TRTMC_NATIVE_BUILD_DIR="$PWD/build"
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/mimi/tests --e2e-model mimi -q
```

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. Weight
quantization does not fit this codec decoder:

- The engine uses 57M of the 96M checkpoint weights. Only the transformer
  linears (25M) are GEMMs that FP8 or NVFP4 could replace. The SEANet decoder
  (15M) is convolutions, and TensorRT has no FP4 convolution. The codebook
  tables (17M) are read by a gather of one row per frame, not by a matmul.
- At the manifest's 25 frames the transformer runs on 50 positions, so each
  GEMM has 50 rows. For comparison, FP8 for `detr`, with GEMMs of 850 to 1050
  rows, gave only 1.01x to 1.03x over fp16 (`families/detr/README.md`).
- The output is a waveform, and the E2E gate allows an error of 0.1% of the
  signal (60 dB SNR). FP8 (E4M3) keeps 3 mantissa bits, a rounding error of up
  to 6% per value, and NVFP4 keeps 1 bit; the error adds up as noise in the
  audio. The family does not build FP16 either.
- The FP8 studies of `bark` and `magpie_tts` quantized only the transformer
  projections and kept their codec decoders (EnCodec, NanoCodec) in fp16.
