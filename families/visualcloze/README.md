# VisualCloze

This family owns `VisualCloze/VisualClozePipeline-384` at revision
`59c469d2772d927ffe55f3543c4d3bd556fd46a4`. It builds the complete
generation pipeline with CLIP, T5, the VAE encoder, the fill transformer, and
the VAE decoder, in bf16 by default; `--precision fp32` builds the FP32
engines. Every engine keeps FP32 inputs and outputs, so the native runtime is
the same for both. The Task is `images_text_to_image_edit`.

Pass three contiguous uint8 RGB images, each 384×384, in this order: example
source, example target, query source. They form a two-row, two-column grid
whose last cell is missing. `task_prompt` describes the example transformation;
the request prompt describes the missing image. The output is that 384×384 RGB
image, as owned float pixels in [0,1]. Prompt strings support printable ASCII
and whitespace; tokenizer control spellings are rejected.

Runtime configuration accepts `task_prompt` (required, nonempty), `num_steps`
(1–1000, default 30), `guidance_scale` (nonnegative, default 30), and `seed`
(uint32, default zero). Distilled guidance is passed to the transformer.
A continuous SplitMix64/Box–Muller stream supplies both sampled row posteriors
and the packed initial noise. Initial-latent replay is unsupported and rejected.
The optional second upsampling/SDEdit pass, other grid shapes, image sizes,
batching, parallelism, and other precisions are unsupported.

The fixed tests compare native SDK pixels with the original FP32 Diffusers
generation pipeline, including posterior sampling, initial noise, the complete
flow schedule, and query cropping. Only the reference random-number provider
is replaced to supply the documented portable stream. FP32 gates are maximum
pixel error 0.002, mean absolute error 0.001, and PSNR at least 45 dB. The bf16
cases (same inputs) gate mean absolute error 0.025 and PSNR at least 22 dB;
bf16 moves single pixels on the sharp shape edges by up to 0.86, so their
maximum error is not gated.

## bf16 default

The bf16 build runs CLIP, T5, the VAE and the fill transformer in bf16; the
RMS normalizations reduce in FP32. Measured with TensorRT 11.5 (one 30-step
request through the native runtime, median of 5):

| GPU | Build | Request | Engine GPU time | Bundle |
|---|---|---|---|---|
| B200 | FP32 | 75.0 s | 29.9 s | 63.0 GiB |
| B200 | bf16 | 24.5 s | 1.35 s | 31.5 GiB |
| B300 | FP32 | 88.2 s | not measured | 63.0 GiB |
| B300 | bf16 | 25.7 s | 1.22 s | 31.5 GiB |

The request time includes reading and deserializing every plan, which the
runtime does for each request; this is most of the bf16 request.

On eight held-out example tasks (30 steps, 384x384) the bf16 engines differ
from the FP32 engines by PSNR 32.1 dB and LPIPS 0.055 on average (worst task
LPIPS 0.19); the Diffusers pipeline in bf16 differs from its FP32 run by the
same amount (PSNR 31.6 dB, LPIPS 0.060, worst 0.27). The FP32 engines match the
FP32 Diffusers pipeline (PSNR 71.5 dB).
