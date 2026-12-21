# SEW-D Tiny

SEW-D Tiny provides single-utterance English speech transcription from 16 kHz
PCM with greedy CTC decoding. The TensorRT backend builds in fp16 by default
(`--precision fp32` keeps the FP32 engine).
The engine uses the actual utterance length and accepts 4,000 to 960,000 frames
by default. The builder's maximum sequence length is measured in PCM frames.

The qualified checkpoint is
[optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h](https://huggingface.co/optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h).
The builder reads its original safetensors weights. The E2E case uses
Transformers SEW-D as the reference. The fp32 case compares the decoded text and
CTC IDs for the same waveform exactly; the fp16 case bounds the word error rate
against the Transformers transcript and the mean per-frame KL of the engine's CTC
distributions against the Transformers logits (`max_word_error_rate`, `max_frame_kl`). See the repository's [asset licenses](../../ASSET_LICENSES.md)
for the audio fixture.

## Precision

fp16 is the default. The convolutions, projections, attention and CTC head run in
fp16; every normalization (the first feature-encoder group norm, the feature,
relative-embedding and encoder layer norms) takes its statistics and affine term in
fp32. The engine still reads fp32 audio and writes fp32 logits, so the runtime and the
bundle format are unchanged. `--precision fp32` builds the previous FP32 engine (TF32
off).

TensorRT 11.5, one utterance, request time (upload of the waveform, engine, download of
the logits, greedy CTC), median of 7 interleaved rounds of 20 requests; B200 / B300:

| Clip | fp32 (ms) | fp16 (ms) | Speedup |
|---|---|---|---|
| 2 s | 2.03 / 1.96 | 1.00 / 1.38 | 2.03x / 1.42x |
| 5 s | 2.09 / 2.01 | 0.95 / 1.35 | 2.19x / 1.49x |
| 15 s | 2.94 / 2.95 | 1.61 / 1.81 | 1.83x / 1.63x |
| 30 s | 5.04 / 5.16 | 3.04 / 3.29 | 1.66x / 1.57x |
| 60 s | 10.71 / 10.76 | 7.47 / 7.49 | 1.43x / 1.44x |

The plan shrinks from 126 to 74 MiB (B200) / 75 MiB (B300). Long clips are bound by the
disentangled attention (score gathers and softmax over all frames), not by the projections.

Quality against the Transformers fp32 model on 399 LibriSpeech test clips (200 clean,
199 other, at most 29.5 s, 8542 words) and six joined clips of 46 to 59 s (892 words),
B200 / B300:

| Engine | WER vs reference text, clips / joined | transcripts equal to Transformers | mean frame KL | non-finite |
|---|---|---|---|---|
| Transformers fp32 | 13.70% / 12.56% | - | - | - |
| fp32 | 13.70% / 12.56% | 399 / 399 | 0.00000 | 0 |
| fp16 | 13.72% / 13.72%, 12.67% / 12.56% | 387 / 389 | 0.00027 / 0.00048 | 0 |

On the E2E clip the fp16 engine gives the exact transcript with a frame KL of
0.000005 / 0.00003; the fp16 premerge case (`sew-d-tiny-100k-ft-ls100h-fp16`)
allows a word error rate of 0.05 and a frame KL of 0.002.
