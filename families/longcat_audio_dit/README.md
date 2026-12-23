# LongCat-AudioDiT text to audio

Builds `ruixiangma/LongCat-AudioDiT-1B-Diffusers` at revision
`f4c063ea37f262ba5e6129ebd80095a6d6a9de4d` as three TensorRT engines:
UMT5 conditioning, latent flow prediction and mono waveform decoding.
The family implements text normalization, tokenization, normalized intermediate
text features, null conditioning, classifier-free guidance and Euler updates.
The checkpoint omits scheduler files; the builder uses the upstream pipeline
constructor's FlowMatch Euler default (shift 1, inverted sigmas).

Use `text_to_audio` with an ASCII prompt. The initial profile uses 11 latent
frames and returns 22528 mono float samples at 24000 Hz (about 0.939 seconds),
corresponding to the pipeline's nominal one-second duration after codec rounding.
Text context is dynamic through 512 tokens. Defaults are 16 steps, guidance 4
and seed 0. Step counts 1 through 1000 are supported. The native seed contract
uses SplitMix64 and Box-Muller Gaussian samples and is independent of Torch's
seed numbering. Other duration profiles and distributed builds are not
implemented.

## Precision

`--precision fp16` is the default; `--precision fp32` builds every engine in
float32. In fp16 the flow transformer and the waveform decoder run their layers
in float16. UMT5 conditioning, the timestep sinusoid, the residual stream of the
flow transformer, its adaptive modulation and the cross-attention query (it
reads the raw residual stream) stay float32: on real prompts the stream reaches
about 4e4, 1.7x below the fp16 limit. Engine inputs and outputs are float32 in
both precisions, so the native runtime is the same.

TensorRT 11.5.0.63, 16 steps, guidance 4, 16-token prompt. Request = UMT5 +
32 flow calls + decoder (GPU time of each engine, median of 50 runs).

| GPU | Precision | Flow call | Decoder | Request | Plans (MiB) |
|---|---|---|---|---|---|
| B200 | fp32 | 6.34 ms | 3.23 ms | 207.3 ms | 1077 + 3751 + 299 |
| B200 | fp16 | 2.74 ms | 0.57 ms | 89.5 ms (2.32x) | 1077 + 1986 + 151 |
| B300 | fp32 | 5.74 ms | 3.10 ms | 188.0 ms | 1077 + 3751 + 299 |
| B300 | fp16 | 2.68 ms | 0.57 ms | 87.4 ms (2.15x) | 1077 + 1986 + 151 |

Quality on 12 held-out prompts (16 steps, guidance 4, the family noise), against
the FP32 Diffusers pipeline: the fp16 flow engine gives waveform SNR 26.8 dB
mean / 15.1 dB worst (B200) and 24.5 / 13.9 dB (B300), log-spectrogram
correlation at least 0.995; the complete fp16 bundle 24.6 / 16.3 dB (B200) and
23.8 / 12.3 dB (B300). The FP32 flow engine gives 91.6 dB. For scale, the same prompt
with another seed has a log-spectrogram correlation of 0.26. No run gave a
non-finite value, including prompts of 2 to 220 tokens and 50 steps at
guidance 7.

Family E2E cases compare every waveform sample with the FP32 Diffusers 0.39.0
pipeline using the same initial latent values, including guided and unguided
sampling at 2 and 3 steps, for both precisions. FP32 gates require absolute
error at most 0.002 and SNR at least 40 dB (measured 8e-7 to 8e-5 and 85 to
107 dB). fp16 gates: unguided at most 0.01 and at least 28 dB (measured 0.0012
to 0.0030 and 37.3 to 42.3 dB), guided at most 0.5 and at least 10 dB (measured
0.08 to 0.18 and 16.0 to 23.5 dB, five builds on B200 and B300); guidance 4
amplifies the fp16 rounding of the two flow calls of each step.
Native tests pin reproducible Gaussian initialization and text normalization.
