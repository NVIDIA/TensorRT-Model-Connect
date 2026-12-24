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
