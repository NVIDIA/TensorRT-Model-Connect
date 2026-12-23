# VibeVoice Acoustic Tokenizer

This family serves the `audio_to_audio` Task for
[microsoft/VibeVoice-AcousticTokenizer](https://huggingface.co/microsoft/VibeVoice-AcousticTokenizer).
Use the C or C++ Task SDK with one mono clip of 1–224,000 samples at 24 kHz.
The result owns reconstructed PCM at the same rate and length as the input.

The family normalizes the input, pads it to the 3,200-sample hop, and crops the
decoded waveform to the original length. Separate TensorRT encoder and decoder
plans pass the deterministic means internally and reconstruct the waveform from
the checkpoint weights. The manifests pin the checkpoint revision and the E2E
compares each precision against Transformers FP32.

## Precision

| `--precision` | Convolutions and activations | Residual stream, RMS-norm statistics, engine I/O |
|---|---|---|
| `fp16` (default) | float16 | float32 |
| `fp32` | float32 (TF32 off) | float32 |

TensorRT 11.5, encoder plus decoder, eager enqueue, 16 held-out LibriSpeech
test-clean clips (up to 9.3 s) against Transformers FP32:

| | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 1 hop (0.13 s) | 12.8 ms | 1.7 ms | 12.2 ms | 1.8 ms |
| 70 hops (9.3 s, the maximum) | 25.7 ms | 4.4 ms | 25.0 ms | 4.2 ms |
| Relative L2, mean / worst clip | 2.1e-6 / 4.0e-6 | 1.6e-3 / 3.8e-3 | 2.1e-6 / 4.3e-6 | 1.5e-3 / 3.7e-3 |
| Largest absolute error | 5.9e-6 | 5.4e-3 | 7.1e-6 | 8.2e-3 |

Plans shrink from 1,314 + 1,317 MiB to 658 + 658 MiB; no output is non-finite.
Over two runs on each GPU the fp16 E2E speech clip measured relative L2 at most
8.5e-3 and a largest absolute error of at most 0.032; its bounds are 0.025 and 0.08.
A float16 residual stream was both slower and less accurate, so it stays float32.

See [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for the owned test audio.
