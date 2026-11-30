# Cosmos Predict2 Video2World

The initial native path targets the diffusers representation of
`nvidia/Cosmos-Predict2-2B-Video2World`: T5 text conditioning, the causal Wan
VAE encoder and decoder, and the Cosmos transformer run as four TensorRT
engines. Export is a build-time operation; native inference uses C++ and
TensorRT. The family owns conditioning, posterior sampling, the Karras
schedule, Euler updates, classifier-free guidance and decoded video layout.

The first profile accepts a 128x128 RGB initial image and produces five
128x128 frames at 16 FPS. It supports one FP32 request, at most 64 text tokens,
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
