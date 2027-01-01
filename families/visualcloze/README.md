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
maximum error is not gated. The FP8 cases gate mean absolute error 0.02 and
PSNR at least 23 dB.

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

## FP8 quantization

`--quantization fp8` (with the bf16 precision) quantizes the fill transformer
while its plan is built. No quantized weights or scales are stored: the weights
are quantized from the checkpoint and the static activation scales are
calibrated in the same build. The BF16 Diffusers pipeline runs 30 steps of
eight generated example tasks (procedural images and fixed prompts in
`quantization.py`) on the GPU, and each quantized projection takes
max(abs(input)) / 448 over all steps; this adds about 2 minutes and the memory
of the BF16 pipeline (about 34 GB on the GPU) to the build. The default stays
`none`.

These projections of the fill transformer run as FP8 (e4m3) GEMMs with a
per-tensor weight scale max(abs(weight)) / 448 and bf16 Dequantize (380 GEMMs):

| Blocks | FP8 | bf16 |
|---|---|---|
| 19 double-stream | `attn.to_q`, `to_k`, `to_v`, `add_q_proj`, `add_k_proj`, `add_v_proj`, `ff.net.0.proj`, `ff.net.2`, `ff_context.net.0.proj`, `ff_context.net.2` | `attn.to_out.0`, `attn.to_add_out`, modulation |
| 38 single-stream | `attn.to_q`, `to_k`, `to_v`, `proj_mlp`, feed-forward columns of `proj_out` | attention columns of `proj_out`, modulation |

`proj_out` is split into its attention and feed-forward parts, which sum to
the original projection. The projections that read the attention output stay
bf16: with an FP8 Quantize there, TensorRT 11.5 fuses it into the attention
and finds no implementation (the build fails, also with an FP32 Dequantize).
The embedders, final layer, text encoders and VAE stay bf16.

Measured with TensorRT 11.5 (one 30-step request, native runtime, bf16 and FP8
bundles timed in turn in one job per GPU, median of 5):

| GPU | Build | Request | Engine GPU time | Transformer, 30 steps | Bundle |
|---|---|---|---|---|---|
| B200 | bf16 | 24.5 s | 1.35 s | 1.33 s | 31.5 GiB |
| B200 | FP8 | 18.7 s | 1.02 s | 1.00 s | 24.1 GiB |
| B300 | bf16 | 25.7 s | 1.22 s | 1.20 s | 31.5 GiB |
| B300 | FP8 | 24.9 s | 0.96 s | 0.94 s | 24.1 GiB |

On the eight held-out example tasks (30 steps) the FP8 engines differ from the
bf16 engines by PSNR 37.9 dB and LPIPS 0.009 on average (worst task LPIPS
0.020) on B200, and by PSNR 37.0 dB and LPIPS 0.011 (worst 0.022) on B300; for
comparison the bf16 engines differ from the FP32 engines by PSNR 32.1 dB and
LPIPS 0.055. No output was non-finite.

NVFP4 was measured and is not offered: with NVFP4 on the feed-forward input
projections (the rest FP8) the transformer is 1.04x faster than FP8 on B200
at LPIPS 0.032 against bf16 (5.9x the FP8 loss); with NVFP4 on all
feed-forward projections it is 1.09x faster at LPIPS 0.071 (13x).
