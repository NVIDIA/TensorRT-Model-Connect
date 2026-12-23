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
profiles, quantization and distributed execution are rejected. This small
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
