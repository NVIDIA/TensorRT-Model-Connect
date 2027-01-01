# Stable Audio Open (`stable_audio`)

Text-to-audio with the diffusers `StableAudioPipeline` checkpoints, on the existing
`text_to_audio` Task: a prompt in, 44.1 kHz stereo float PCM out.

| Checkpoint | Revision | Parameters (stored) |
| --- | --- | --- |
| [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0) | `f21265c1e2710b3bd2386596943f0007f55f802e` | 1.21 B DiT + Oobleck + projection, 0.11 B T5-base encoder, F32 |

The repository is gated: accept the Stability AI Community License on its page before
downloading it. The license is not Apache-2.0; read its terms before using the weights.

## Bundle

Three TensorRT engines, built with the network API from the checkpoint's safetensors:

| Section | Network | Precision |
| --- | --- | --- |
| `conditioner.plan` | T5 encoder, text projection, padding mask, start / end duration conditioners | FP32 always (runs once per prompt; T5 is prone to FP16 overflow) |
| `transformer.plan` | `StableAudioDiTModel`, batch 1-2 (the guidance branches) | FP32 activations. For `fp16`, the denoiser splits both operands of each projection into FP16 components and accumulates the leading and cross products in FP32 |
| `vae_decoder.plan` | `AutoencoderOobleck` decoder, weight norm and Snake parameters folded | `fp32`, or `fp16` with FP16 activations and FP32 convolution accumulation |

plus `tokenizer.json` (the checkpoint's T5 tokenizer, used as is) and `runtime.json`
(shapes, special token ids, duration range and the scheduler configuration).

The FP16 denoiser stores the high and residual weight components as FP32 constants.
TF32 tensor cores multiply these components exactly. Keeping the cross products reduces
projection rounding error over the repeated denoising steps.

```bash
trtmc build stabilityai/stable-audio-open-1.0 --revision f21265c1e2710b3bd2386596943f0007f55f802e \
  -o stable-audio-open-1.0.bundle
trtmc generate-audio stable-audio-open-1.0.bundle --prompt "The sound of a hammer hitting a wooden surface." \
  --set "negative_prompt=Low quality." --set audio_end_in_s=10 --set num_inference_steps=100 --seed 0 \
  --output hammer.wav
```

Build options: `--precision fp16|fp32` (default `fp16`), backend `trt`. The text length is the
tokenizer's padded length (128 for this checkpoint); quantization, batching, tensor or
context parallelism and KV-cache options are rejected.

The default is `fp16`. With TensorRT 11.5.0.63, one request with the default 100 steps and
guidance (two conditioner calls, 100 denoiser calls at batch 2 and the decoder, GPU time)
takes 3.94 s on B200 and 3.63 s on B300 with `fp16`, against 10.31 s and 9.92 s with
`fp32` (2.6x and 2.7x). On 10 prompts (the E2E cases plus 7 others) the `fp16` audio is
48 to 49 dB from the official FP32 pipeline driven by the same noise on average (worst
prompt 34 dB); the official FP16 pipeline is 28 to 29 dB from it.

## Request options

The Task's config fields (`--set NAME=VALUE` on the CLI, `--seed` for `seed`):

| Config field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `negative_prompt` | string | absent | Prompt of the unconditional guidance branch. Absent: that branch is all zeros, as in diffusers |
| `audio_start_in_s` | float | 0.0 | Start of the returned audio, and the start-time conditioning |
| `audio_end_in_s` | float | the model window (47.55 s) | End of the returned audio, and the total-time conditioning |
| `num_inference_steps` | int | 100 | Denoising steps, 1-1000 |
| `guidance_scale` | float | 7.0 | Classifier-free guidance; 1.0 or less runs one branch |
| `seed` | int | 0 | Seed of the family noise generator |

Like diffusers, the pipeline always denoises the whole latent window (1,024 frames,
47.55 s) and returns samples `[int(start * 44100), int(end * 44100))`, clipped to the
window. Start and end must lie in the duration conditioners' range [0, 512] s, end must
exceed start, `end - start` must not exceed the window, and start must lie inside the
window (below 47.55 s): a request that would return no samples is rejected, where
diffusers returns empty audio. `guidance_scale` must be a finite float32 value.

## Sampling and noise

The sampler is diffusers' `CosineDPMSolverMultistepScheduler` (SDE DPM-Solver++, first
or second order, exponential or Karras sigmas, v- or epsilon-prediction, EDM
preconditioning, final sigma zero), checked against diffusers 0.39.0 in
`tests/cpp/test_sampling.cpp`. Its reference implementation draws the SDE noise from a
torchsde Brownian tree; this family draws all noise from its own counter-based
generator instead (`runtime/noise.h`: SplitMix64 words, Box-Muller in double, stream 0
for the initial latents and stream `i + 1` for step `i`). Generated audio therefore
differs from a diffusers run with the same seed, while it is distributed the same way.
`tests/family_noise.py` mirrors the generator so that tests can hand the same noise to
the reference pipeline.

## Tokenizer

The runtime tokenizes with a copy of the repository's T5 unigram tokenizer over the
checkpoint's `tokenizer.json`:
whitespace split, Metaspace pieces, Viterbi over the vocabulary with a run of unknown
characters fused into one `<unk>` (as the tokenizers Unigram model does), truncation to
127 pieces plus `</s>`, padding to 128. transformers 5 builds the T5 tokenizer without a
normalizer, while the runtime applies the part of the file's Precompiled normalizer that
drops control characters and maps Unicode spaces to spaces, so a prompt that contains
control characters can tokenize differently. Special-token text typed into a prompt (for
example `</s>`) is tokenized as ordinary text, while transformers maps it to the special
token. The E2E checks the token ids of every
prompt against the official tokenizer, and `tests/cpp/test_tokenizer.cpp` checks
whitespace, unknown-character and non-ASCII prompts against ids from the tokenizers
library.

## Validation

`tests/test_e2e.py` builds the bundle, runs the native CLI and the C / C++ SDK
consumers, and runs the official diffusers pipeline with the native initial latents and
step noise replayed into it. Each case checks the prompt token ids against the official
tokenizer and these numeric criteria (relative L2):

- Waveform error against the official FP32 audio has a limit of 1e-2 for FP32 bundles.
  For FP16 bundles, the limit is the larger of 1e-2 and the official FP16 run's error
  with the same noise, capped at 0.5.
- Each engine is compared on inputs recorded from the official FP32 run. The conditioner
  limit is 1e-4 for each encoded prompt. The FP32 denoiser and decoder limits are 1e-4
  per denoiser call and on the final latents, respectively. For FP16, each limit is the
  larger of 1e-3 and 1.25 times the corresponding official FP16 error on the same inputs.

| Manifest | Checkpoint | Precision |
| --- | --- | --- |
| `stable-audio-open-1.0.json` | the published checkpoint | FP16 (premerge: `stable-audio-open-1.0-hammer`) |
| `stable-audio-open-1.0-fp32.json` | the published checkpoint | FP32 |
| `stable-audio-random-full*.json` | random weights of the published architecture with the pretrained T5-base encoder, generated by `tests/random_checkpoint.py` | FP16, FP32 |
| `stable-audio-random-tiny.json` | a tiny random checkpoint | FP32 |

`tests/test_engines.py` compares each engine with its diffusers module on the tiny
checkpoint (GPU only; its text projection is a linear layer, the published one is the
identity). On the CPU, `tests/cpp/test_sampling.cpp` checks the noise generator and the
scheduler, `tests/cpp/test_request.cpp` the config fields, checks, sample window and
token framing, and `tests/cpp/test_tokenizer.cpp` the tokenizer.

## FP8 quantization study (not shipped)

FP8 builds of the denoiser were built and measured with TensorRT 11.5.0.63 on B200 and
B300. FP8 is not shipped: it is much faster than the default build, but its audio moves
far from the official pipeline, much further than the default build or the official FP16
pipeline. Builds accept only `quantization=none`.

Recipe (no FP8 or NVFP4 checkpoint of Stable Audio Open 1.0 is published, so the DiT was
self-quantized from the FP32 checkpoint):

- Per-tensor FP8 e4m3 weights (`amax / 448`) and static per-tensor input scales. The
  scales came from forward pre-hooks (`max(abs(input)) / 448`, the ModelOpt `max`
  statistic) on the official FP32 pipeline over 16 calibration prompts (music and sound
  effects, 100 steps, none of them in the measurement set). Graph: input -> Quantize ->
  Dequantize (FP16) -> MatMul, FP8 weight -> Dequantize (FP16) -> MatMul, bias in FP16.
- Study graph: the transformer-block projections and the attention run in FP16 (FP16
  GEMMs); the residual stream, layer norms, rotary embedding and the embedders stay as in
  the default build. The "FP16 GEMMs" row is this graph without FP8; it is the control for
  the FP8 rows.
- Subsets, per DiT block: the feed-forward network (`ff.net.0.proj` value and gate halves
  and `ff.net.2`, always together), the feed-forward network plus self-attention q / k / v
  and cross-attention q, the feed-forward network with per-output-channel weight scales,
  and FP8 weights only (W8A16, FP16 activations) on the feed-forward network.
  Quantizing the attention output projections as well fails to build on TensorRT 11.5
  (FP8 Quantize after the fused attention). Calibrated input amax: `ff.net.2` 9 to 74
  (median 18), the other inputs 1.4 to 47.
- The conditioner and the decoder stay as in the default build.

Measurement: 10 prompts (the three E2E cases plus 7 others; 6 to 20 s, the case's step
count, 100 for most), the family noise for the seed, native CLI. Quality: waveform SNR
and the log-spectrogram correlation against the official FP32 pipeline driven by the same
noise (mean / worst prompt), and the teacher-forced relative L2 of each denoiser call of
the hammer case on the official FP32 inputs (median / max). Time: DiT call with both
guidance branches (batch 2) and request = 2 conditioner calls + 100 DiT calls + decoder
(GPU time of each engine, median of 20 to 30 runs), all builds on the same GPU.

| GPU | Build | DiT plan MiB | DiT call ms | Request ms | SNR dB mean / worst | Spectral corr. mean / worst | Per-call rel. L2 median / max |
|---|---|---|---|---|---|---|---|
| B200 | FP32 | 4145 | 101.9 | 10313 | 92.0 / 83.7 | 1.000 / 1.000 | |
| B200 | FP16 (default) | 12427 | 39.2 | 3945 | 49.0 / 33.6 | 0.985 / 0.952 | |
| B200 | FP16 GEMMs (control) | 2163 | 7.02 | 722 | 29.5 / 18.8 | 0.985 / 0.951 | 3.2e-4 / 3.9e-3 |
| B200 | FP8 feed-forward | 1515 | 5.67 | 587 | 10.0 / -2.2 | 0.953 / 0.832 | 5.9e-3 / 4.0e-2 |
| B200 | FP8 feed-forward + q / k / v | 1301 | 5.26 | 546 | 8.6 / -1.8 | 0.953 / 0.829 | 7.4e-3 / 4.6e-2 |
| B200 | FP8 feed-forward, per-channel weights | 1516 | 5.63 | 584 | 6.6 / -2.9 | 0.946 / 0.897 | 8.4e-3 / 4.6e-2 |
| B200 | FP8 weights only (W8A16) feed-forward | 1947 | 6.76 | 697 | 12.2 / -2.3 | 0.966 / 0.917 | 2.7e-3 / 2.4e-2 |
| B300 | FP32 | 4145 | 98.0 | 9918 | 90.7 / 75.0 | 1.000 / 1.000 | |
| B300 | FP16 (default) | 12427 | 36.1 | 3628 | 48.4 / 34.2 | 0.985 / 0.952 | 3.5e-5 / 2.3e-4 |
| B300 | FP16 GEMMs (control) | 2163 | 6.38 | 658 | 27.1 / 9.7 | 0.984 / 0.951 | 3.9e-4 / 4.2e-3 |
| B300 | FP8 feed-forward | 1515 | 5.38 | 557 | 10.8 / -2.2 | 0.967 / 0.919 | 5.9e-3 / 4.1e-2 |
| B300 | FP8 feed-forward + q / k / v | 1301 | 5.10 | 529 | 9.5 / -2.0 | 0.957 / 0.903 | 7.4e-3 / 4.6e-2 |
| B300 | FP8 feed-forward, per-channel weights | 1516 | 5.45 | 565 | 6.0 / -2.8 | 0.944 / 0.886 | 8.5e-3 / 4.6e-2 |
| B300 | FP8 weights only (W8A16) feed-forward | 1947 | 6.48 | 668 | 12.6 / -2.3 | 0.966 / 0.917 | 2.7e-3 / 2.4e-2 |

For scale: the official FP16 pipeline is 29.3 dB (B200) and 27.8 dB (B300) from the
official FP32 audio on average, with a mean correlation of 0.983. No FP8 build gave a
non-finite value. The engine inspector shows FP8 e4m3 GEMM kernels for the quantized
projections (24 `ff.net.2` GEMMs and 24 fused gate / value GEMMs in the feed-forward
plan), and the plan shrinks by the expected 647 MiB.

Every FP8 subset loses about 16 to 23 dB of mean SNR against the FP16 GEMM control and
its worst prompts end at or below 0 dB, while it is only 1.19x to 1.33x faster per DiT
call than that control. FP8 weights alone (W8A16, no activation quantization) lose about
as much, so most of the loss comes from 8-bit weights over the 100 sampler steps, not
from the activation scales; per-output-channel weight scales do not help. NVFP4 was not
measured, since FP8 weights already lose too much.
