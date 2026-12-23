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

## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on
the fp16 graph (`--precision fp16`, the default; FP8 with the fp32 graph is
refused). The default build stays unquantized. No FP8 or NVFP4 checkpoint and no
official quantization config exist for this model, so the recipe is the public
ModelOpt / TensorRT one for speech encoders: every linear of every encoder layer,
per-tensor scales.

- Quantized (240 GEMMs): the two feed-forward modules (`intermediate_dense`,
  `output_dense`), `linear_q`, `linear_k`, `linear_v`, `linear_out` and the two
  pointwise convolutions of all 24 layers. Each becomes `input -> Quantize ->
  Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`.
- Unquantized: the feature-encoder convolutions, the feature projection, the
  depthwise convolution, the norms and the CTC head.
- Weights are quantized while the graph is built (one scale per tensor,
  `max(abs(weight)) / 448`); FP8 weights are never stored.
- Activation scales are static, one per projection, in
  `fp8_activation_scales.json`. `calibrate_fp8_scales.py` (developer tool, not
  used by the build) records `max(abs(input)) / 448` over 192 LibriSpeech
  validation clips of at most 20 s (96 `clean`, 96 `other`) through the
  Transformers fp32 model. No scale is above 3.6x the median of its kind. A
  checkpoint without an entry is refused and the error names the tool; an
  already quantized checkpoint is refused.

TensorRT 11.5, same jobs and clips as in "Precision"; request time, FP8 against
the fp16 default, B200 / B300:

| Clip | fp16 (default) | fp16 + FP8 | FP8 vs fp16 |
|---|---|---|---|
| 2 s | 2.36 / 2.17 ms | 2.54 / 2.39 ms | 0.93x / 0.91x |
| 5 s | 2.66 / 2.42 ms | 2.70 / 2.45 ms | 0.98x / 0.99x |
| 10 s | 3.39 / 3.09 ms | 3.25 / 3.00 ms | 1.04x / 1.03x |
| 20 s | 5.22 / 4.70 ms | 5.02 / 4.52 ms | 1.04x / 1.04x |

The plan is 48% smaller (1123 to 584 MiB). The plan inspector shows FP8 GEMM
kernels for the quantized projections. Short clips are bound by kernel launches,
so FP8 helps only from about 10 s on.

Quality against the Transformers fp32 model on the 390 test clips (B200 / B300):

| Engine | WER vs reference text | Transcripts equal to Transformers | Mean frame KL |
|---|---|---|---|
| fp16 | 2.38% / 2.38% | 390 / 390 | 0.00017 / 0.00023 |
| fp16 + FP8 | 2.46% / 2.38% | 357 / 357 | 0.0151 / 0.0152 |
| FP8, activation scales x0.3 | 2.98% | 279 | 0.29 |
| FP8, activation scales x0.1 | 100% | 0 | 2.1 |

No FP8 logit is non-finite on the test clips or on the stress inputs listed in
"Precision".

The premerge case `conformer-rope-large-ctc-fp8` bounds the word error rate of
the full waveform against the Transformers transcript at 0.25 (two words of
nine) and the mean per-frame KL at 0.01 (measured 0.0011 to 0.0042 on the full
and 0.0005 to 0.0013 on the half waveform). Builds with every activation scale
multiplied by 0.1 or 0.3 fail it (word error rate 100%, and KL 0.059 on the full
waveform).
