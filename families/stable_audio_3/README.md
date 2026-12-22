# Stable Audio 3

Text-to-audio for the post-trained Stable Audio 3 latent diffusion models
(`diffusion_objective: rf_denoiser`) published in the native
[`stable-audio-3`](https://github.com/Stability-AI/stable-audio-3) layout, written
for [`stabilityai/stable-audio-3-medium`](https://huggingface.co/stabilityai/stable-audio-3-medium).
The family implements the `text_to_audio` Task and returns 44.1 kHz stereo PCM.

## Pipeline

The bundle holds three engines, the T5Gemma tokenizer and `runtime.json`:

| Engine | Computes | Precision |
|---|---|---|
| `conditioner.plan` | T5Gemma encoder (256 prompt tokens, learned padding embedding) and the `seconds_total` embedding | T5Gemma in BF16, the dtype the checkpoint stores and the reference runs; the embedder in the bundle precision |
| `dit.plan` | one DiT step: velocity for latents `[1, 256, T]`, time, conditioning and the number of valid latents | bundle precision, FP32 for RMSNorm, rotary angles and Fourier features |
| `decoder.plan` | SAME decoder: latents `[1, 256, T]` to audio `[1, 2, 4096 T]` | bundle precision, FP32 for the rotary angles |

The runtime sizes the render like `StableAudioModel.generate` (duration plus 6 s
of headroom, aligned to 2 latents, capped at 120 s), runs the sampler on the
host (pingpong sampler, LogSNR-shifted schedule), masks the headroom, clamps to
[-1, 1] and cuts the output to the requested duration.

## Use

```bash
python -m tensorrt_model_connect build --model stabilityai/stable-audio-3-medium \
  --output stable-audio-3-medium.bundle --precision fp16
trtmc generate-audio stable-audio-3-medium.bundle --runtime-root <build> \
  --prompt "Gentle rain on a tin roof with distant rolling thunder" \
  --set duration=10 --set steps=8 --seed 42 --output rain.wav
```

Task config fields: `duration` (seconds, default 120), `steps` (default 8),
`seed` (default -1 = random). Builds accept `fp16` (default, the reference's
`model_half=True`) and `fp32`; one prompt per call.

## Behaviour that follows the reference

- Medium requires Flash Attention 2 upstream. The DiT therefore hides padded
  latents from every query exactly (varlen semantics), and the decoder attends
  within one latent group on each side (`window_size=(17, 17)`).
- The reference loads T5Gemma with Transformers' default `sdpa` attention, which
  does not apply `attn_logit_softcapping`; the conditioner engine does not either.
- The decoder is deterministic. The official `generate()` adds noise in the
  decoder at inference (bottleneck `noise_regularize`, decoder `mask_noise`); the
  family leaves both out on purpose, as Stability AI's own TensorRT and MLX ports
  of the SAME decoder do, and the E2E oracle switches them off the same way.
- FP16 bundles follow the reference's `model.to(torch.float16)`: parameters and
  buffers are rounded to FP16 (also those the FP32 islands use, such as the
  rotary frequencies), and FP16 GEMMs (linear layers) accumulate in FP32 as the
  reference's cuBLAS GEMMs do. Attention runs through TensorRT's IAttention in
  the bundle precision.
- Gaussian noise comes from a family-owned counter-based generator
  (`runtime/sampling.h`, twin in `tests/family_sampling.py`), so a seed gives the
  same audio on every platform and the official pipeline can be fed the same noise.

Not supported: base checkpoints (`rectified_flow`, such as `medium-base`: they
are sampled with classifier-free guidance and negative prompts), the inpainting
and audio-to-audio heads (they need Task contracts for masked and conditioning
audio), LoRA adapters, batches.

## Validation

`tests/test_e2e.py` builds the bundle, renders through the native CLI and the C
and C++ SDK consumers, and compares the audio with the official pipeline
(`tests/official_reference.py`) run on the same prompt, duration, steps and
noise: waveform SNR and multi-resolution log-spectrogram correlation. Eight
sampler steps amplify small numeric differences: running only the official
T5Gemma in FP32 instead of BF16 already leaves the official audio 21-35 dB SNR
from itself. The floors therefore sit between the measured native-vs-official
agreement and runs with another seed or prompt (`test_e2e.py` records the
calibration). It needs
`TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, `TRTMC_NATIVE_BUILD_DIR`, a checkout of the
reference at the revision in `tests/reference-source.json` in
`TRTMC_REFERENCE_SOURCE_DIR`, and the checkpoint (cached, or
`TRTMC_STABLE_AUDIO_3_MODEL_DIR`). The checkpoint is gated on the Hub.

## FP8 quantization study (not shipped)

FP8 builds of the DiT were built and measured against the FP16 default with
TensorRT 11.5.0.63 on B200 and B300. FP8 is not shipped: it is faster, but the
audio moves much further from the official pipeline than the default build
does. Builds accept only `quantization=none`.

Recipe (no FP8 or NVFP4 checkpoint of Stable Audio 3 is published, so the DiT
was self-quantized from the FP32 checkpoint):

- Per-tensor FP8 e4m3 weights (`amax / 448`) and static per-tensor input
  scales. The scales came from forward pre-hooks (`max(abs(input)) / 448`, the
  ModelOpt `max` statistic) on the official FP16 pipeline over 32 calibration
  prompts (music and sound effects, 10 to 120 s, all 8 sampler steps). Graph:
  input -> Quantize -> Dequantize (FP16) -> MatMul, FP8 weight -> Dequantize
  (FP16) -> MatMul, bias in FP16.
- Candidates, per DiT block: `self_attn.to_qkv`, `self_attn.to_out`,
  `cross_attn.to_q`, `cross_attn.to_kv`, `cross_attn.to_out`, `ff.ff.0.proj`
  (gate and value) and `ff.ff.2` (down). The input of `ff.ff.2` is heavy-tailed
  (calibrated amax 86 to 1092, median 243; the other inputs 6 to 41). The
  conditioner, the decoder, the DiT embedders and `project_in` / `project_out`
  stay as in the default build. All subsets built on TensorRT 11.5, including
  the attention output projections (the differential attention puts a
  subtraction between the attention and the Quantize).
- In the study, the DiT linear layers that stay unquantized ran as FP16 GEMMs
  instead of the default FP32 products of FP16 values; that alone moves the
  audio as much as the "FP16 GEMMs" row below.

Measurement: 14 held-out prompts (the two E2E prompts plus 12 others; 10 to
120 s, mostly 30 s), 8 steps, the family noise for the seed, native CLI. Quality
is waveform SNR and the smallest log-spectrogram correlation of
`tests/test_e2e.py`, against the official FP16 pipeline on the same prompt,
duration, steps and noise (mean / worst prompt). Time: DiT step and request at
a 30 s render (388 latents), request = conditioner + 8 DiT steps + decoder
(GPU time of each engine, median of 20 runs), all builds in one job per GPU.

| GPU | Build | DiT plan MiB | DiT step ms (x default) | 30 s request ms (x default) | SNR dB mean / worst | Spectral corr. mean / worst |
|---|---|---|---|---|---|---|
| B200 | FP16 (default) | 3988 | 5.19 | 55.5 | 14.7 / 5.8 | 0.949 / 0.906 |
| B200 | FP8, all 7 | 1364 | 4.07 (1.27x) | 46.6 (1.19x) | 7.4 / 0.5 | 0.913 / 0.848 |
| B200 | FP8, all but `to_out` | 1470 | 4.13 (1.26x) | 47.0 (1.18x) | 7.4 / 0.8 | 0.917 / 0.857 |
| B200 | FP8, all but `ff.ff.2` | 1581 | 4.24 (1.23x) | 47.9 (1.16x) | 7.0 / 0.9 | 0.914 / 0.831 |
| B200 | FP8, `ff.ff.0.proj` only | 2224 | 4.45 (1.17x) | 49.6 (1.12x) | 9.3 / 2.4 | 0.931 / 0.878 |
| B200 | FP16 weights rounded to FP8 (no FP8 kernel) | 2654 | 4.57 | | 6.5 / -0.2 | 0.896 / 0.802 |
| B300 | FP16 (default) | 3988 | 5.03 | 53.7 | 14.0 / 4.3 | 0.948 / 0.899 |
| B300 | FP8, all 7 | 1365 | 3.80 (1.33x) | 43.8 (1.23x) | 6.7 / -1.0 | 0.893 / 0.761 |
| B300 | FP8, all but `to_out` | 1471 | 3.83 (1.31x) | 44.1 (1.22x) | 7.2 / 2.4 | 0.906 / 0.821 |
| B300 | FP8, all but `ff.ff.2` | 1579 | 3.92 (1.29x) | 44.7 (1.20x) | 7.3 / 0.5 | 0.909 / 0.820 |
| B300 | FP8, `ff.ff.0.proj` only | 2224 | 4.17 (1.21x) | 46.8 (1.15x) | 8.7 / 2.6 | 0.912 / 0.822 |
| B300 | FP16 weights rounded to FP8 (no FP8 kernel) | 2655 | 4.30 | | 6.4 / -0.5 | 0.887 / 0.798 |

No build gave a non-finite value. For scale: on the same prompts, the default
build itself is 4.3 to 34.7 dB from the official audio; the E2E calibration in
`tests/test_e2e.py` measured at most 1.3 dB and a correlation of 0.89 between
runs with another seed or prompt. Every FP8 subset loses about 5 to 7 dB of
mean SNR, and its worst prompt falls to or below the other-seed correlation.
Rounding only the weights to FP8 inside FP16 GEMMs gives the same loss, so the
loss comes from 8-bit weights in the eight-step sampler, not from the FP8
kernels or the activation scales. Excluding the heavy-tailed `ff.ff.2` input or
the attention output projections does not help.

Where the time goes (B200, default DiT step at 30 s, TensorRT layer profile):
GEMMs 35%, attention 18%, and 43% in the FP32 islands and elementwise layers
(RMSNorm, rotary, modulation), so FP8 GEMMs can save at most about a third of a
DiT step.

FP16 GEMMs: running every linear layer of the three engines as a 16-bit GEMM
(instead of an FP32 product of FP16 values with TF32) gives a 1.15x (B200) and
1.16x (B300) request, an SNR of 13.6 / 13.5 dB and a spectral correlation of
0.942 / 0.930 (mean, B200 / B300). It is not done: TensorRT's FP16 GEMM misses
`test_fp16_linear_accumulates_in_fp32` (largest error 0.0059 against one FP16
ulp), so it would drop the FP32 accumulation that the family matches to the
reference's cuBLAS GEMMs.

| Format | Ship rule | Result |
|---|---|---|
| FP8 | >= 0.8x of the default speed on B200 and B300, small loss, no NaN | 1.12x to 1.23x request, no NaN, but SNR to the official audio halves (14 -> 7 dB mean) and the worst prompts reach other-seed distance. Not shipped. |
