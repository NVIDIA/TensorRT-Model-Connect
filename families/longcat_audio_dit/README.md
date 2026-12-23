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

## FP8 quantization study (not shipped)

FP8 builds of the flow transformer were built and measured against the fp16
default with TensorRT 11.5.0.63 on B200 and B300. FP8 is not shipped: it is at
most 1.08x faster, and the audio moves much further from the FP32 pipeline
than the fp16 default does. Builds accept only `quantization=none`.

Recipe (no FP8 or NVFP4 checkpoint of LongCat-AudioDiT is published, so the
flow transformer was self-quantized from the FP32 checkpoint):

- Per-tensor FP8 e4m3 weights (`amax / 448`) and static per-tensor input
  scales. The scales came from forward pre-hooks (`max(abs(input)) / 448`, the
  ModelOpt `max` statistic) on the FP32 Diffusers model over 32 calibration
  prompts (sound effects and music, 16 steps, guidance 4, both flow calls of
  every step). Graph: input -> Quantize -> Dequantize (fp16) -> MatMul, FP8
  weight -> Dequantize (fp16) -> MatMul, bias in fp16.
- Candidates, per block: `self_attn.to_q`, `to_k`, `to_v`, `to_out.0`,
  `cross_attn.to_q`, `to_k`, `to_v`, `to_out.0`, `ffn.ff.0` and `ffn.ff.3`.
  `cross_attn.to_q` reads the raw residual stream (calibrated amax 889 to
  33485, median 18871; the other inputs 3.4 to 109) and stays out of every
  subset below. UMT5, the decoder, the embedders, the adaptive modulation and
  `proj_out` stay as in the default build. All subsets built on TensorRT 11.5,
  including the attention output projections.

Measurement: 12 held-out prompts, 16 steps, guidance 4, the family noise for
the seed. Only the flow engine changes; quality is waveform SNR and
log-spectrogram correlation against the FP32 Diffusers pipeline (mean / worst
prompt). Time: one flow call, and the request = UMT5 + 32 flow calls + decoder
(GPU time of each engine, median of 50 runs, 16-token prompt).

| GPU | Build | Flow plan MiB | Flow call ms (x default) | Request ms (x default) | SNR dB mean / worst | Spectral corr. mean / worst |
|---|---|---|---|---|---|---|
| B200 | fp16 (default) | 1986 | 2.74 | 89.5 | 26.8 / 15.1 | 0.998 / 0.995 |
| B200 | FP8, 9 projections | 1181 | 2.56 (1.07x) | 83.9 (1.07x) | 4.4 / -2.4 | 0.924 / 0.561 |
| B200 | FP8, `ffn.ff.0` and `ffn.ff.3` | 1557 | 2.72 (1.01x) | 88.8 (1.01x) | 8.5 / -2.0 | 0.976 / 0.951 |
| B300 | fp16 (default) | 1986 | 2.68 | 87.4 | 24.5 / 13.9 | 0.998 / 0.996 |
| B300 | FP8, 9 projections | 1181 | 2.48 (1.08x) | 81.3 (1.08x) | 4.0 / -2.6 | 0.939 / 0.739 |
| B300 | FP8, `ffn.ff.0` and `ffn.ff.3` | 1558 | 2.72 (0.98x) | 88.8 (0.98x) | 7.6 / -2.1 | 0.959 / 0.824 |

No build gave a non-finite value. For scale, the same prompt with another seed
has a log-spectrogram correlation of 0.26. The flow calls see 11 audio rows and
a few text rows, so the GEMMs are small and FP8 saves little time. On an fp16
build that also stores the residual stream in fp16, the same picture holds
(SNR 7.5 / 6.8 dB with FP8 feed-forward, 8.5 / 8.3 dB with only `ffn.ff.0`,
B200 / B300), and rounding only the weights to FP8 inside fp16 GEMMs gives
nearly the same loss (feed-forward 8.9 / 9.2 dB, 9 projections 6.7 / 6.6 dB
against 4.8 / 4.2 dB with FP8 kernels), so the loss comes mainly from 8-bit
weights in the guided 16-step sampler, not from the FP8 kernels or the
activation scales.
