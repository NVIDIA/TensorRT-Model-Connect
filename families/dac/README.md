# Descript Audio Codec

The profile targets `descript/dac_44khz` at revision
`c1bc521685adf9cfe247bc39a5ca58917eda1ac4`, using Transformers 5.3.0 as the
unmodified reference. It supports one mono waveform of 1..65536 samples at
44100 Hz with all nine 1024-entry codebooks. The native codec pads the right
edge with zeros to a multiple of 512, preserves the original audio length, and
trims decoded PCM to that length. It rejects other formats and codebook counts.

Family-owned TensorRT graphs implement the dilated residual encoder, Snake
activations, factorized normalized residual quantizers, and transposed-convolution
decoder. Encoding preserves the upstream maximum-score expression and eval-mode
straight-through arithmetic. Decoding reconstructs the waveform from integer
codebooks. TensorRT executes all neural math, without custom GPU kernels or
Torch inference in the native runtime.

The generic native `IAudioCodec` Task carries PCM format, codebook-major integer
indices, original audio frame count, and an opaque codec/profile identity.
The family validates identity, rate, channels, dimensions, length and every
index before decoding. Returned token and waveform vectors own their storage.

## Precision

| `--precision` | Encoder and decoder convolutions | Quantizer, engine I/O |
|---|---|---|
| `fp16` (default) | float16 | float32 |
| `fp32` | float32 (TF32 off) | float32 |

TensorRT 11.5, 65,536 samples (1.5 s), 16 held-out LibriSpeech test-clean clips
against Transformers FP32:

| | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| Encode | 4.5 ms | 1.0 ms | 4.4 ms | 1.0 ms |
| Decode | 7.5 ms | 1.1 ms | 7.2 ms | 1.1 ms |
| Round trip with copies | 12.2 ms | 2.4 ms | 11.8 ms | 2.4 ms |

fp16 rounding flips near-tie quantizer choices: on speech 95.3% of codes (worst
clip 89%) and 99.4% of first-codebook codes match. Steady tones and chirps have
many near ties: only 25% of their codes match, but the round trip reproduces the
input as well as FP32 does (SNR against the input 21.7 dB vs 21.5 dB, each of 6
signals within 1.2 dB). Decoding the same codes differs from Transformers by
relative L2 8e-4 (worst 1.4e-3). Log-mel distance of the speech round trip to the
input is 0.608 (Transformers FP32: 0.600). Plans shrink from 87 + 209 MiB to
45 + 106 MiB. The fp16 E2E bounds the code agreement over all inputs, requires
each round trip to stay within 2 dB of the reference round-trip SNR, and checks
the waveform against the Transformers decoding of the native codes.

## Bundle identity

Each bundle build stores a fresh `dac-44khz-<precision>:bundle-v1:` UUID with its pair
of plans. Tokens are portable between copies of that bundle. Independently
built bundles always have different identities, including builds from the same
weights; decoding rejects their tokens before inference. Rebuilding therefore
requires re-encoding tokens. Older bundles with the unverified revision-only
label must also be rebuilt, and their tokens must be re-encoded.

```
trtmc encode-audio dac.bundle --input input.wav --output codes.json
trtmc decode-audio dac.bundle --input codes.json --output decoded.wav
```

FP32 tests require exact integer codes and full waveform agreement at `5e-4` absolute
and `1e-4` relative tolerance for speech, tones, a chirp, silence, and repetition.
Small nondegenerate model stages use `5e-5` absolute and relative tolerance.
Native checks cover rejection recovery, codebook identity and metadata; generic
CLI tests cover PCM channel preservation and integer parsing bounds.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_dac` and `dac_e2e`, then run
`pytest families/dac/tests --e2e-model dac -q` with `TRTMC_DAC_MODEL_DIR`,
`TRTMC_RUNTIME_ROOT` and `TRTMC_BINARY` configured. Quantization, mixed precision,
sharding, dynamic KV caches, text, image and video profiles are rejected.
