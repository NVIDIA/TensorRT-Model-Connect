# UniSpeech-SAT speaker embedding

The TensorRT bundle (fp16 by default) for `microsoft/unispeech-sat-base-plus-sv` exposes
the `audio_to_speaker_embedding` Task through the native SDK. It returns
the checkpoint's 512-element x-vector after TDNN statistics pooling and
projection.

The initial single-GPU profile accepts one mono 16 kHz PCM float32 utterance,
from 8,000 through 160,000 samples, with values in [-1, 1]. The checkpoint
uses the waveform's original scale. The result contains the raw embedding
with an empty embedding-space identifier because the local checkpoint has
no canonical space identifier. Applications can compare vectors they
know were produced by the same model and configuration.

The manifest pins the checkpoint revision and compares the native SDK
vectors and their pairwise cosine score with the upstream Transformers
x-vector reference on two recorded speech clips.

## Precision

The default build is fp16; `--precision fp32` builds the previous float32 engine
(TF32 off). In fp16 the convolutions, projections and attention of the speech
encoder run in fp16; every norm takes its statistics and affine term in float32,
and the weighted layer sum, the TDNN layers, the statistics pooling and the
x-vector projection stay in float32. The engine still reads the float32 waveform
and writes the float32 embedding, so the runtime and the bundle format do not
change.

TensorRT 11.5, request time (waveform upload, engine, embedding download), median
of 7 rounds of 20 requests on LibriSpeech speech, B200 / B300:

| Utterance | fp32 | fp16 (default) | Speedup |
|---|---|---|---|
| 1 s | 5.49 / 5.37 ms | 1.35 / 1.33 ms | 4.1x / 4.0x |
| 3 s | 5.75 / 5.63 ms | 1.46 / 1.47 ms | 3.9x / 3.8x |
| 5 s | 6.35 / 6.11 ms | 1.59 / 1.59 ms | 4.0x / 3.8x |
| 10 s | 8.24 / 8.02 ms | 2.11 / 2.10 ms | 3.9x / 3.8x |

The plan is 385 MiB in fp32 and 205 / 207 MiB in fp16.

Quality against the Transformers fp32 model on 400 LibriSpeech test utterances
(every k-th row of `clean` and `other` `test`, 72 speakers, cut to at most 10 s),
B200 / B300:

| Engine | Speaker EER (all pairs) | Mean / smallest embedding cosine | Mean / largest pair-score error |
|---|---|---|---|
| Transformers fp32 | 8.57% | - | - |
| fp32 | 8.57% | 1.0 / 1.0 | 0 / 1e-6 |
| fp16 | 8.59% | 0.999999 / 0.999995 | 0.0002 / 0.0019 |

The pair-score error is the change of the cosine score of a pair of utterances.
No fp16 embedding is non-finite on the test utterances or on silence, white noise,
clipped loud speech, a square wave and the shortest accepted input.

The fp16 premerge case runs the two clips of the fp32 case and bounds each value
at 0.05 absolute plus 5% relative error, the embedding cosine at 0.9999 and the
pair-score error at 0.005 (measured: cosine 0.999999, pair-score error 0.0003 to
0.0005).
