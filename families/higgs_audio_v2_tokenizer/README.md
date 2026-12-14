# Higgs Audio V2 tokenizer

This family builds the decoder half of the Higgs Audio V2 audio tokenizer
(`eustlb/higgs-audio-v2-tokenizer` in the manifest) for
`audio_codebook_tokens_to_audio`: codec tokens (8 residual codebooks of 1024
entries at 25 frames per second, 1 to 250 frames) to 24 kHz mono PCM, as one
FP32 TensorRT engine at batch 1. The engine holds the codebook lookups and
their output projections, the `fc2` projection and the DAC convolutional
decoder (transposed convolutions with strides 8, 5, 4, 2 and 3, Snake
activations). The encoders, including the HuBERT semantic model, are not
built. The manifest builds 50 frames (2 seconds of audio).

## Build and run

```bash
python -m pip install -r families/higgs_audio_v2_tokenizer/requirements.txt
export PYTHONPATH=core/builder:apps/benchmark:.
python -m tensorrt_model_connect build eustlb/higgs-audio-v2-tokenizer \
  --revision 0e3a9177c2991016b8e5e17d23aa474ee665bef2 \
  --precision fp32 --max-sequence-length 50 \
  --output higgs-audio-v2-tokenizer.bundle
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON
cmake --build build --parallel 8 --target trtmc trtmc_backend_trt \
  trtmc_model_higgs_audio_v2_tokenizer test_higgs_audio_v2_tokenizer_runtime
```

Applications call the public `trtmc::AudioCodebookTokensToAudio` Task
(`trtmc/audio.hpp`). `families/higgs_audio_v2_tokenizer/tests/cpp/test_runtime.cpp`
is a minimal consumer: it reads codebook-major little-endian int32 tokens
(8 x frames) and writes float32 PCM.

```bash
build/test_higgs_audio_v2_tokenizer_runtime higgs-audio-v2-tokenizer.bundle \
  "$PWD/build" codes.i32 audio.f32 50
```

## Validate

The E2E encodes 2 seconds of LibriSpeech speech (gains 1.0 and 0.25) with the
transformers `HiggsAudioV2TokenizerModel` to get real tokens, decodes them with
the engine and with PyTorch FP32 (TF32 off), and requires a maximum absolute
error of at most 1e-4 and an SNR of at least 60 dB. The checkpoint comes from
the Hugging Face cache at the pinned revision, or from
`TRTMC_HIGGS_AUDIO_V2_TOKENIZER_MODEL_DIR`.

```bash
export TRTMC_BINARY="$PWD/build/trtmc"
export TRTMC_RUNTIME_ROOT="$PWD/build"
export TRTMC_NATIVE_BUILD_DIR="$PWD/build"
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/higgs_audio_v2_tokenizer/tests \
  --e2e-model higgs_audio_v2_tokenizer -q
```

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. Weight
quantization does not fit this codec decoder:

- The engine uses 21.6M of the 201M checkpoint weights; the large parts of the
  checkpoint (HuBERT semantic model, acoustic and semantic encoders) are not
  built. 20.2M (94%) of the engine weights are DAC convolutions, and TensorRT
  has no FP4 convolution. The only linears (codebook output projections and
  `fc2`, 0.8M) are GEMMs of 50 rows at the manifest's 50 frames; the codebook
  tables (0.5M) are read by a gather, not by a matmul.
- The output is a waveform, and the E2E gate allows an error of 0.1% of the
  signal (60 dB SNR). FP8 (E4M3) keeps 3 mantissa bits, a rounding error of up
  to 6% per value, and NVFP4 keeps 1 bit; the error adds up as noise in the
  audio. The family does not build FP16 either.
- The FP8 studies of `bark` and `magpie_tts` quantized only the transformer
  projections and kept their codec decoders (EnCodec, NanoCodec) in fp16.
