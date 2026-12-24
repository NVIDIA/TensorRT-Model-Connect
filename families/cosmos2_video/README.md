# Cosmos Predict2 Video2World

The initial native path targets the diffusers representation of
`nvidia/Cosmos-Predict2-2B-Video2World`: T5 text conditioning, the causal Wan
VAE encoder and decoder, and the Cosmos transformer run as four TensorRT
engines. Export is a build-time operation; native inference uses C++ and
TensorRT. The family owns conditioning, posterior sampling, the Karras
schedule, Euler updates, classifier-free guidance and decoded video layout.

The first profile accepts a 128x128 RGB initial image and produces five
128x128 frames at 16 FPS. It supports one request, at most 64 text tokens,
2–32 sampling steps, a seed and optional negative prompt/guidance. Other
profiles, quantization other than FP8 (below) and distributed execution are
rejected. This small
profile validates the full checkpoint computation and does not establish
quality at the upstream production resolution.

The family uses a C++ Gaussian stream for posterior and initial noise. Its
seed stream is not PyTorch's generator stream. Accuracy tests replay the exact
Gaussian operands into an independent Diffusers reference, compare complete
float video output through the public SDK, and verify the CLI PNG output.
The first decoded frame is marked as conditioned context. Checkpoint access
must be granted before the pinned manifest can run. Store generated plans,
videos and evidence outside source control.

The independent Diffusers reference requires `cosmos_guardrail` and the two
additional pinned checkpoint repositories declared in `hf_dependencies` in
the manifest. Its child process resolves the upstream library's default
repository names through private aliases to those exact cached snapshots.
It keeps the shared cache unchanged and runs with network access disabled.

## Precision

The four engines build in bf16 by default, the precision the checkpoint is
stored and published in. Every engine input and output stays float32, so the
runtime is the same for both precisions. In bf16 the video encoder is
exported through the FX exporter: the legacy exporter's bf16 encoder returned
non-finite latents. `--precision fp32` keeps the float32 engines (TF32 off).

TensorRT 11.5, engines driven from Python, median GPU time of one request
(prompt encoder, video encoder, the denoiser calls, video decoder):

| Build | B200, 2 steps | B300, 2 steps | B200, 32 steps, guidance 3 | B300, 32 steps, guidance 3 | Plans |
|---|---|---|---|---|---|
| fp32 | 73.95 ms | 71.46 ms | 1124.4 ms | 1083.7 ms | 25.9 GiB |
| bf16 (default) | 9.18 ms (8.1x) | 9.16 ms (7.8x) | 208.9 ms (5.4x) | 215.2 ms (5.0x) | 13.0 GiB |

Quality against the Diffusers float32 pipeline on 8 held-out images and
prompts with the same Gaussian operands (mean LPIPS of the five frames, B200;
B300 within 0.03):

| Sampling | fp32 engine | bf16 engine | Diffusers bf16 pipeline |
|---|---|---|---|
| 2 steps, no guidance | 0.000 | 0.022 | 0.026 |
| 4 steps, guidance 3 | 0.000 | 0.178 | 0.192 |
| 16 steps, guidance 3 | 0.014 | 0.147 | 0.168 |

The bf16 engines are as close to float32 as the upstream bf16 pipeline;
guided multi-step sampling amplifies the bf16 rounding of each denoiser call
in both. No output was non-finite.

The bf16 E2E case compares 2- and 4-step videos without guidance against the
Diffusers float32 reference (largest error 0.2, at least 36 dB PSNR; measured
0.07 to 0.09 and 41 to 47 dB).

## Quantization

`--quantization fp8` (with the default `--precision bf16`) quantizes the
feed-forward up and down projections of all 28 denoiser blocks to FP8 (e4m3)
while the engine is built: per-tensor weight scales from the bf16 checkpoint
and static per-tensor activation scales from `fp8_activation_scales.json`. No
FP8 checkpoint of this model is published. The default stays
`--quantization none`.

The scales were calibrated once with `calibrate_fp8_scales.py`
(`max(abs(input)) / 448` over every denoiser call of 16 prompts and real
images at 4, 8 and 32 steps with guidance 3). Users do not run calibration;
another model config raises and names the tool.

Kept bf16: the attention projections (their inputs have outliers, and FP8
q, k and v doubled the 2-step LPIPS against fp32; an FP8 Quantize after the
fused attention does not build with TensorRT 11.5), the adaptive norms, the
embeddings, the final layer, the text encoder and the VAE.

TensorRT 11.5, same timing as above, FP8 against the bf16 default:

| GPU | 2 steps, no guidance | 32 steps, guidance 3 | Denoiser call | Denoiser plan |
|---|---|---|---|---|
| B200 | 9.11 ms (1.01x) | 202.3 ms (1.03x) | 3.16 ms (1.03x) | 2842 MiB (-24%) |
| B300 | 8.74 ms (1.05x) | 189.3 ms (1.14x) | 3.08 ms (1.13x) | 2842 MiB (-24%) |

Quality on the same 8 held-out images and prompts (mean LPIPS against the
Diffusers fp32 pipeline; B200 and B300 within 0.001 for FP8):

| Sampling | bf16 engine | FP8 engine |
|---|---|---|
| 2 steps, no guidance | 0.022 | 0.050 |
| 4 steps, guidance 3 | 0.178 | 0.226 |
| 16 steps, guidance 3 | 0.147 | 0.203 |

One denoiser call has a relative error of 0.066 against fp32 (bf16: 0.033).
No output was non-finite. The FP8 E2E case uses the bf16 case's videos and
reference with a largest error of 0.3 and at least 32 dB PSNR (measured 0.12
to 0.13 and 36.8 to 40.7 dB on B200 and B300); activation scales multiplied
by 0.1 (largest error 0.77) or 0.3 (27.1 dB) fail it.

NVFP4 of the same projections was measured and is not supported: it is not
faster than FP8 (2 steps 9.04 ms on B200 and 8.80 ms on B300) and its error
is about 2.3x the FP8 error in the E2E videos (RMS), 2.1x in 2-step LPIPS.
