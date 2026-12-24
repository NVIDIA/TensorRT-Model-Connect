# Data2Vec Audio Base CTC

This family builds [facebook/data2vec-audio-base-960h](https://huggingface.co/facebook/data2vec-audio-base-960h)
(revision `32331f3123e703528918aa688a9a38232d58c872`) for the
`speech_transcription` Task on one TensorRT GPU. It takes 16 kHz PCM,
averages interleaved channels to mono, and returns the greedy CTC transcript
and collapsed token IDs. The default engine profile accepts 400 to 480,000
samples. `--max-sequence-length` sets the upper bound in samples.

```bash
trtmc build facebook/data2vec-audio-base-960h -o data2vec.bundle \
  --revision 32331f3123e703528918aa688a9a38232d58c872
trtmc transcribe data2vec.bundle --input speech.wav
```

The engine takes the original waveform length. It applies channel
normalization to each convolutional frame, encodes the five grouped
positional convolutions, and computes CTC logits without padding or a KV
cache. Use the existing C/C++ Speech Transcription Task for SDK calls.

The fp32 premerge cases compare the CLI and C++ SDK transcripts and token IDs
against Transformers on the original LibriSpeech WAV and at both profile
bounds. Boundary WAVs are generated from the same utterance. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for fixture provenance.

## Precision

The default build is fp16; `--precision fp32` builds the previous float32 engine
(TF32 off). In fp16 the convolutions, projections, attention and CTC head run in
fp16; every normalization takes its statistics and affine term in float32, and the
attention query is scaled before the score product. The engine still reads the
float32 waveform and writes float32 logits, so the runtime and the bundle format do
not change.

TensorRT 11.5, request time (waveform upload, engine, logits download and greedy
CTC), median of 7 rounds of 20 requests on LibriSpeech speech, B200 / B300:

| Clip | fp32 | fp16 (default) | Speedup |
|---|---|---|---|
| 2 s | 4.54 / 4.52 ms | 1.00 / 1.19 ms | 4.5x / 3.8x |
| 5 s | 5.12 / 4.96 ms | 1.09 / 1.29 ms | 4.7x / 3.8x |
| 10 s | 7.51 / 7.31 ms | 1.44 / 1.55 ms | 5.2x / 4.7x |
| 20 s | 12.71 / 12.40 ms | 2.03 / 2.14 ms | 6.3x / 5.8x |
| 30 s | 19.17 / 18.73 ms | 2.75 / 2.72 ms | 7.0x / 6.9x |

The plan is 358 MiB in fp32 and 182 / 183 MiB in fp16.

Quality against the Transformers fp32 model on 399 LibriSpeech test clips of at
most 30 s (200 `clean`, 199 `other`, 8542 words), B200 / B300:

| Engine | WER vs reference text | Transcripts equal to Transformers | Mean frame KL |
|---|---|---|---|
| Transformers fp32 | 3.89% | - | - |
| fp32 | 3.89% | 399 / 399 | < 1e-9 |
| fp16 | 3.89% / 3.89% | 395 / 396 | 5.1e-5 / 5.4e-5 |

No fp16 logit is non-finite on the test clips or on silence, white noise, clipped
loud speech, a square wave, a full 30 s clip and the shortest accepted clip.

The fp16 premerge cases bound the word error rate against the Transformers
transcript at 0.1 and the mean per-frame KL of the engine's CTC distributions
against the Transformers logits at 0.005 (measured 0 and 2.9e-5 to 3.5e-5 on the
original WAV, 1.6e-4 to 1.7e-4 at the 30 s bound), and the largest logit error of
the 400-sample case at 0.1 (measured 0.013).

## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on
the fp16 graph (`--precision fp16`, the default; FP8 with the fp32 graph is
refused). The default build stays unquantized. No FP8 or NVFP4 checkpoint and no
official quantization config exist for this model, so the recipe is the public
ModelOpt / TensorRT one for speech encoders: every linear of every encoder layer,
per-tensor scales.

- Quantized (72 GEMMs): `q_proj`, `k_proj`, `v_proj`, `out_proj`,
  `intermediate_dense` and `output_dense` of all 12 layers. Each becomes
  `input -> Quantize -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`.
- Unquantized: the feature-encoder and positional convolutions, the feature
  projection, the norms and the CTC head.
- Weights are quantized while the graph is built (one scale per tensor,
  `max(abs(weight)) / 448`); FP8 weights are never stored.
- Activation scales are static, one per projection, in
  `fp8_activation_scales.json`. `calibrate_fp8_scales.py` (developer tool, not
  used by the build) records `max(abs(input)) / 448` over 192 LibriSpeech
  validation clips of at most 30 s (96 `clean`, 96 `other`) through the
  Transformers fp32 model. No scale is above 3.8x the median of its kind. A
  checkpoint without an entry is refused and the error names the tool; an
  already quantized checkpoint is refused.

TensorRT 11.5, same measurement as in "Precision"; request time, B200 / B300:

| Clip | fp16 (default) | fp16 + FP8 | FP8 vs fp16 |
|---|---|---|---|
| 2 s | 1.00 / 1.19 ms | 1.03 / 1.25 ms | 0.98x / 0.95x |
| 5 s | 1.09 / 1.29 ms | 1.12 / 1.31 ms | 0.97x / 0.99x |
| 10 s | 1.44 / 1.55 ms | 1.40 / 1.46 ms | 1.02x / 1.06x |
| 20 s | 2.03 / 2.14 ms | 1.89 / 2.01 ms | 1.08x / 1.07x |
| 30 s | 2.75 / 2.72 ms | 2.35 / 2.53 ms | 1.17x / 1.08x |

The plan is 44% smaller (182 to 101 MiB). The plan inspector shows FP8 GEMM
kernels for the quantized projections. Short clips are bound by kernel launches;
an earlier run on B300 gave 0.92x to 1.03x for the same clips, so on B300 FP8 is
about as fast as fp16 and the gain is the plan size.

Quality against the Transformers fp32 model on the 399 test clips of
"Precision" (same on B200 and B300):

| Engine | WER vs reference text | Transcripts equal to Transformers | Mean frame KL |
|---|---|---|---|
| fp16 | 3.89% | 395 / 396 | 5e-5 |
| fp16 + FP8 | 3.86% | 347 | 0.029 |
| FP8, activation scales x0.3 | 13.1% to 13.3% | 110 / 111 | 0.79 |
| FP8, activation scales x0.1 | 100% | 0 | 2.9 |

No FP8 logit is non-finite on the test clips or on the stress inputs listed in
"Precision". Leaving `out_proj` in fp16 (3.77% to 3.89%, KL 0.027) or
quantizing only the feed-forward module (3.95% to 3.97%, KL 0.016, 128 MiB) was
not faster and not clearly better.

The FP8 premerge cases run the E2E clip and the 30 s case and bound the word
error rate against the Transformers transcript at 0.25 and the mean frame KL at
0.2 (measured: WER 0, KL 0.075 and 0.040 on B200 and B300). Builds with every
activation scale multiplied by 0.3 (KL 0.92 to 1.24) or 0.1 (WER 100%) fail
both cases on both GPUs. There is no FP8 minimum-length case: on a 400-sample
input the largest logit error reaches 0.9 to 1.9, which is too noisy to bound.
