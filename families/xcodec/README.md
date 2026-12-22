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
