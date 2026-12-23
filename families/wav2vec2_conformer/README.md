# Wav2Vec2 Conformer

This family runs `facebook/wav2vec2-conformer-rope-large-960h-ft` (rotary
positions, 24 Conformer layers, width 1024, CTC head) as TensorRT speech
transcription. The engine reads one unpadded 16 kHz mono waveform, normalizes it,
and writes the CTC logits; the native Task decodes them greedily. The default
build holds 1024 frames (20.48 s); `--max-sequence-length` sets another frame
capacity up to the checkpoint's `max_source_positions`.

## Precision

The default build computes in fp16. Every layer norm takes its statistics and
affine term in fp32, the attention query is scaled before the score product, and
the engine still reads fp32 audio and writes fp32 logits, so the runtime and the
bundle format are the same as before. `--precision fp32` builds the previous fp32
engine (TF32 off).

TensorRT 11.5, batch 1, one request (upload, engine, download, greedy CTC) on
LibriSpeech speech, median of 7 interleaved rounds in one job per GPU; B200 / B300:

| Clip | fp32 | fp16 (default) | Speedup |
|---|---|---|---|
| 2 s | 10.13 / 10.22 ms | 2.36 / 2.17 ms | 4.3x / 4.7x |
| 5 s | 12.85 / 13.67 ms | 2.66 / 2.42 ms | 4.8x / 5.7x |
| 10 s | 20.97 / 23.29 ms | 3.39 / 3.09 ms | 6.2x / 7.6x |
| 20 s | 40.84 / 42.37 ms | 5.22 / 4.70 ms | 7.8x / 9.0x |

The plan is half the size (2236 to 1123 MiB).

Quality against the Transformers fp32 model on 390 LibriSpeech test clips of at
most 20 s (195 `clean`, 195 `other`; 7930 words), B200 and B300:

| Engine | WER vs reference text | Transcripts equal to Transformers | Mean frame KL |
|---|---|---|---|
| Transformers fp32 | 2.38% | - | - |
| fp32 | 2.38% | 390 / 390 | < 1e-9 |
| fp16 | 2.38% | 390 / 390 | 0.00017 / 0.00023 |

No logit is non-finite on these clips, on silence, white noise, a clipped loud
clip, a square wave, a full 20.48 s clip or the shortest accepted clip.

The fp32 premerge case `conformer-rope-large-ctc` requires the exact CTC labels
and text of the Transformers model. The fp16 case `conformer-rope-large-ctc-fp16`
bounds the word error rate of the full waveform against the Transformers
transcript (0.12, one word of nine) and the mean per-frame KL of the engine's CTC
distributions against the Transformers logits (0.002; measured 1.2e-5 on the full
and 1e-6 to 3e-6 on the half waveform).
