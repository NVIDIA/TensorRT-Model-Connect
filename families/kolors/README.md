# Kolors ChatGLM prompt token features

This family builds the complete ChatGLM prompt encoder from
`Kwai-Kolors/Kolors-diffusers` at revision
`7e091c75199e910a26cd1b51ed52c28de5db3711`. The `text_to_token_features`
Task returns 4096-dimensional rows in FP32 for one sequence of supplied token
IDs. It includes all 28 causal multi-query attention blocks, half-head rotary
positions with adjacent pairs, RMS normalization, all SwiGLU MLPs and final
normalization. The default build is fp16 (see "fp16 default");
`--precision fp32` promotes the published FP16 checkpoint tensors to FP32.

Every supplied token ID is valid, including zero. The default sequence
profile spans 1–64 tokens; requests start at position zero with no retained
KV state. Tokenization, the diffusion UNet/VAE/scheduler and image generation
are outside this prompt-feature slice.

The direct native Task test strictly loads the pinned weights into independent
Diffusers 0.43 `ChatGLMModel` in FP32, without changing its computation, and
compares every token row at lengths 1, 5, 13, 32 and 64, plus a repeated short
request: the FP32 bundle within `atol=0.001` and `rtol=0.0001`, the fp16
bundle by the relative L2 error of each request (at most 0.02) and the cosine
of each token row (at least 0.9995). The CLI emits a `[token, feature]` matrix
of shape `[length, 4096]`. The reference uses PyTorch's standard CPU SDPA.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/kolors/tests --e2e-model kolors -q
```

Set `TRTMC_KOLORS_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`
to the pinned pipeline root and native build.

## fp16 default

The fp16 build stores the weights in fp16 (the checkpoint's own values) and
runs the projections, rotary positions, attention and SwiGLU in fp16. The
residual stream and the RMS normalizations stay FP32, the causal mask uses a
finite value (-30000) in fp16, and the engine returns FP32 features, so the
native runtime is the same for both precisions.

Speed, TensorRT 11.5, GPU time of one request (median of 5 x 200 back-to-back
launches of the engine):

| GPU | Precision | 8 tokens | 32 tokens | 64 tokens | Plan |
|---|---|---|---|---|---|
| B200 | FP32 | 11.25 ms | 11.28 ms | 19.61 ms | 22.3 GiB |
| B200 | fp16 | 3.06 ms (3.7x) | 2.93 ms (3.8x) | 3.13 ms (6.3x) | 11.1 GiB |
| B300 | FP32 | 11.00 ms | 10.98 ms | 19.03 ms | 22.3 GiB |
| B300 | fp16 | 3.11 ms (3.5x) | 2.82 ms (3.9x) | 3.09 ms (6.2x) | 11.1 GiB |

Quality against the Diffusers FP32 `ChatGLMModel` on 24 held-out image prompts
(12 English, 12 Chinese, 518 tokens; relative L2 error per prompt, cosine per
token row):

| Build | Mean relative L2 | Max relative L2 | Min token cosine |
|---|---|---|---|
| FP32 engine, B200 and B300 | 1.3e-6 | 1.9e-6 | 0.9999998 |
| fp16, B200 | 0.04% | 0.05% | 0.9999995 |
| fp16, B300 | 0.25% | 0.38% | 0.99996 |
| Diffusers fp16 `ChatGLMModel` (floor) | 0.12% | 0.13% | 0.999995 |

No output was non-finite. The largest residual-stream value over 48 other
image prompts is 653, inside the fp16 range; the residual stream stays FP32
anyway at no measurable cost.

## FP8 quantization

`--precision fp16 --quantization fp8` runs the q/k/v, attention output,
`dense_h_to_4h` (gate and up) and `dense_4h_to_h` (down) projections of all 28
layers as FP8 GEMMs (W8A8, per-tensor scales). The embedding, RMS
normalizations, rotary positions, attention core, SwiGLU and the FP32 residual
stream stay as in the fp16 build; the Dequantize writes fp16. No FP8
checkpoint exists and nothing derived from the weights is stored: every build
quantizes the published weights (scale `amax(W) / 448`) and calibrates the
static activation scales (`amax(input) / 448`, q/k/v share one) with an FP32
PyTorch pass over the 48 image prompts in `calibration_prompts.json` (24
English, 24 Chinese, written for this purpose and stored as ChatGLM token IDs).
Calibration adds about 18 seconds on a GPU to the build. The default build
stays unquantized.

Speed, TensorRT 11.5, measured as in the fp16 section (same job per GPU):

| GPU | Build | 8 tokens | 32 tokens | 64 tokens | Plan |
|---|---|---|---|---|---|
| B200 | fp16 | 3.04 ms | 2.92 ms | 3.12 ms | 11.1 GiB |
| B200 | FP8 | 2.38 ms (1.28x) | 2.19 ms (1.33x) | 2.35 ms (1.33x) | 5.8 GiB |
| B300 | fp16 | 3.15 ms | 2.86 ms | 3.26 ms | 11.1 GiB |
| B300 | FP8 | 2.40 ms (1.31x) | 2.11 ms (1.35x) | 2.40 ms (1.36x) | 5.8 GiB |

The plan has 140 FP8 GEMM layers. Quality against the Diffusers FP32
`ChatGLMModel` on the 24 held-out prompts of the fp16 section:

| Build | Mean relative L2 | Max relative L2 | Mean token cosine | Min token cosine |
|---|---|---|---|---|
| fp16, B200 and B300 | 0.04% to 0.25% | 0.05% to 0.38% | 0.999999 | 0.99996 |
| FP8, B200 | 3.5% | 4.6% | 0.9993 | 0.9963 |
| FP8, B300 | 3.5% | 4.4% | 0.9993 | 0.9973 |

No output was non-finite. The error is spread over all projection kinds:
leaving the down projections, the attention output projections, the first and
last two layers or all attention projections in fp16 gives 2.7% to 3.4% mean
relative L2 for 5% to 33% larger plans and no faster engine. Random token IDs
(the FP32 and fp16 E2E inputs) are farther from the calibration prompts: 7%
to 10% relative L2. The FP8 E2E case checks six held-out prompts (relative L2
at most 0.08 per prompt, token cosine at least 0.99); it fails with the
activation scales multiplied by 0.3 (relative L2 0.26) or 0.1 (0.66).

NVFP4 was measured and is not used: NVFP4 MLP projections (FP8 attention)
give 10.5% mean relative L2 (3x FP8; minimum token cosine 0.93) and NVFP4 for
`dense_h_to_4h` alone 8.3% (2.4x FP8), at about the speed of FP8 (0.96x to
1.07x at 32 tokens). An
FP32 Dequantize (FP32 GEMM output) gives wrong features on TensorRT 11.5
(48% relative L2), so the Dequantize writes fp16.
