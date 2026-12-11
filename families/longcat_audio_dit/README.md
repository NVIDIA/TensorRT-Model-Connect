# LongCat-AudioDiT text to audio

Builds `ruixiangma/LongCat-AudioDiT-1B-Diffusers` at revision
`f4c063ea37f262ba5e6129ebd80095a6d6a9de4d` as three FP32 TensorRT engines:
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
seed numbering. Other precision, duration profiles and distributed builds are
not implemented.

Family E2E cases compare every waveform sample with Diffusers 0.39.0 using the
same initial latent values, including guided and unguided sampling at 2 and
3 steps. Gates require absolute error at most 0.002 and SNR at least 40 dB.
Native tests pin reproducible Gaussian initialization and text normalization.
