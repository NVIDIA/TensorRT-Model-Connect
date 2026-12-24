# X-Codec HuBERT General

The native `audio_codec` profile targets [hf-audio/xcodec-hubert-general](https://huggingface.co/hf-audio/xcodec-hubert-general)
at `240735a1ade315cb9b22604fe898e7df03d67378`.
It accepts 1 to 65,536 normalized mono PCM samples at 16 kHz and uses all eight
codebooks (4 kbps). Encoding right-pads to a complete 320-sample frame.
Decoding trims the result to the original audio length carried in the tokens.

The encoder averages all HuBERT hidden states, combines semantic and DAC
acoustic features, and performs Euclidean residual vector quantization.
The decoder sums codebook embeddings and reconstructs the waveform with the
X-Codec variant of the DAC decoder.

## Precision

| `--precision` | HuBERT, acoustic encoder, acoustic decoder | Norm statistics, feature fusion, quantizer, engine I/O |
|---|---|---|
| `fp16` (default) | float16 | float32 |
| `fp32` | float32 (TF32 off) | float32 |

TensorRT 11.5, 65,536 samples (4.1 s), 16 held-out LibriSpeech test-clean clips
against Transformers FP32:

| | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| Encode | 8.4 ms | 2.1 ms | 8.2 ms | 2.1 ms |
| Decode | 3.5 ms | 0.6 ms | 3.4 ms | 0.6 ms |
| Round trip with copies | 12.1 ms | 2.9 ms | 11.8 ms | 3.0 ms |

fp16 rounding flips near-tie quantizer choices: on speech 96.2-96.5% of codes
(worst clip 89%) and 99.4-99.7% of first-codebook codes match; on steady tones and
chirps 69% match, with the same log-mel distance of the round trip to the input
(0.049 vs 0.051 for FP32, bins more than 60 dB below the peak ignored). Decoding
the same codes differs from Transformers by relative L2 1.5e-3 (worst 2.1e-3).
Log-mel distance of the speech round trip to the input is 0.683 (Transformers
FP32: 0.685). Plans shrink
from 565 + 112 MiB to 333 + 74 MiB. The fp16 E2E bounds the code agreement and
checks the waveform against the Transformers decoding of the native codes.

The `IAudioCodec` Task returns integer codebook indices and an opaque bundle
identity. Copies of a bundle retain that identity. A separate build produces a
new identity, so tokens must be encoded again after rebuilding.

```sh
trtmc encode-audio xcodec.bundle --input input.wav --output codes.json
trtmc decode-audio xcodec.bundle --input codes.json --output decoded.wav
```

The checkpoint E2E compares token indices and waveforms to Transformers. It
uses a speech recording (see `ASSET_LICENSES.md`), a chirp and a short tone.

## FP8 quantization study (not shipped)

FP8 was measured and is not offered: it is no faster than the fp16 default on B200 or
B300, quantizing HuBERT or the acoustic encoder changes 20% to 50% of the codes, and
quantizing the acoustic decoder raises its error against Transformers about 40x. The
only gain is a smaller plan.

Recipe: the linears of every HuBERT encoder layer (attention and feed-forward) and
the dense convolutions with at least 16 input and output channels of the acoustic
encoder and decoder (the transposed up-sampling convolutions, the HuBERT feature
extractor, the fusion layers and the quantizer stayed fp16), 126 layers, as
`Quantize -> Dequantize(fp16) -> MatMul / Convolution` with an FP8 weight
(per-output-channel scale `amax / 448`, computed at build time) and a static
per-tensor input scale (max of `|input| / 448` over 16 LibriSpeech clean validation
clips). The plans run FP8 GEMM kernels (about 65% of the profiled time is in layers
that read FP8 tensors).

TensorRT 11.5, 65,536 samples, 16 held-out LibriSpeech test-clean clips against
Transformers FP32:

| Item | fp16 (default) | FP8 all | FP8 HuBERT only | FP8 acoustic decoder only |
|---|---|---|---|---|
| Round trip with copies, B200 | 3.18 ms | 2.97 ms (1.07x) | 3.21 ms (0.99x) | 3.00 ms (1.06x) |
| Round trip with copies, B300 | 2.93 ms | 2.96 ms (0.99x) | 2.96 ms (0.99x) | 3.04 ms (0.96x) |
| Encode, B200 / B300 | 2.20 / 2.10 ms | 2.13 / 2.09 ms | 2.21 / 2.08 ms | 2.15 / 2.14 ms |
| Plans (encoder + decoder) | 333 + 74 MiB | 243 + 67 MiB | 252 + 74 MiB | 333 + 67 MiB |
| Codes equal to Transformers | 96.5% | 47.6% | 80.2% | 96.3% |
| Decoder relative L2 on the reference codes, mean | 0.15% | 6.3% | 0.15% | 6.3% |
| Non-finite values | 0 | 0 | 0 | 0 |
