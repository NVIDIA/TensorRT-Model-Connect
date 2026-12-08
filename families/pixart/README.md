# PixArt

This family builds PixArt-Sigma XL (`PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`)
for `image_generation` as three TensorRT engines: the T5 text encoder, the DiT
denoiser (28 blocks, hidden size 1152, 16 heads) and the VAE decoder. The
runtime runs the denoising loop with classifier-free guidance, so each step
calls the DiT twice (conditional and unconditional), at batch 1. The manifests
build fp16 at 512 x 512 and 1024 x 1024 (T5 kept in fp32) and fp32 with tensor
parallel size 4. `--quantization fp8` (with `--precision fp16 --fp32-layer 0`,
one GPU) runs the T5 encoder linears in FP8 (see FP8 quantization); the default
stays `none`.

## FP8 quantization

`--quantization fp8` quantizes the T5-XXL text encoder of the original
checkpoint at build time; no FP8 or NVFP4 checkpoint and no official
quantization config exist for PixArt-Sigma. The DiT denoiser and the VAE
decoder are the default engines. It needs `--precision fp16` and
`--fp32-layer 0` (the T5 graph in fp32, as in the manifests): the fp16 T5 graph
gives non-finite embeddings, with or without FP8.

### Summary

TensorRT 11.4.0.106, PixArt-Sigma-XL-2-1024-MS, against the default build
(fp16, T5 fp32). A request is two T5 calls (prompt and empty negative prompt),
40 DiT calls (20 steps with guidance) and one VAE call.

| Item | default | FP8 | FP8 vs default |
|---|---|---|---|
| T5 plan | 18190 MiB | 6575 MiB | -64% |
| Bundle (1024) | 19488 MiB | 7873 MiB | -60% |
| T5 call, B200 / B300 | 8.69 / 7.74 ms | 5.01 / 4.40 ms | 1.73x / 1.76x |
| Request 1024, B200 / B300 | 500.3 / 444.4 ms | 492.9 / 437.7 ms | 1.015x / 1.015x |
| Request 512, B200 / B300 | 183.5 / 175.0 ms | 176.2 / 168.3 ms | 1.04x / 1.04x |
| 1024: LPIPS / PSNR vs PyTorch fp32, B200 | 0.041 / 27.8 dB | 0.078 / 24.4 dB | +0.037 LPIPS |
| 1024: LPIPS / PSNR vs PyTorch fp32, B300 | 0.039 / 27.9 dB | 0.080 / 24.4 dB | +0.041 LPIPS |
| 512: LPIPS / PSNR vs PyTorch fp32, B200 and B300 | 0.106 / 21.6 dB | 0.136 / 20.1 dB | +0.030 LPIPS |
| Non-finite outputs | 0 | 0 | none |

The gain is size: the bundle is 2.5x smaller and the request is 1% to 4%
faster. The images move about as far from the PyTorch fp32 images as running the
T5 encoder in bf16 in PyTorch does at 512 (LPIPS 0.151 both) and about twice as
far at 1024 (0.080 vs 0.042), see "T5 precision reference".

### Recipe

| Choice | Decision |
|---|---|
| Quantized | T5 `layer.0.SelfAttention.q`, `.k`, `.v` and `layer.1.DenseReluDense.wi_0`, `.wi_1`, `.wo` of the 24 encoder blocks (140 of 144; see outlier rule) |
| Kept unquantized (fp32) | token embedding, relative attention bias, layer norms and final norm, attention output projection `o` (TensorRT 11.4 cannot build an FP8 Quantize right after the fused attention; 11.1 can) |
| Not quantized | DiT denoiser and VAE decoder (see the DiT study below) |
| Graph | T5 graph in fp32: `input -> Quantize -> Dequantize(fp32) -> MatMul`, weight `FP8 constant -> Dequantize(fp32)` |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static per tensor; ModelOpt `FP8_DEFAULT_CFG` (max) on the diffusers pipeline (fp32) over 128 prompts of `Gustavosta/Stable-Diffusion-Prompts` (the ModelOpt diffusers default) plus the empty negative prompt (`calibrate_fp8_scales.py`) |
| Outlier rule | a scale above 20x the median of the same projection stays unquantized (`null`); measured: `wo` of blocks 7, 10, 22 and 23 (massive activations) |
| Scale file | `fp8_activation_scales.json`, keyed by the T5 config plus two weight sums |
| Checks | an already-quantized text encoder, an fp16 T5 graph, precision fp32, tensor parallelism and other formats are refused |

### Method

- GPUs: B200 and B300, one GPU per job; TensorRT 11.4.0.106 (target) and
  11.1.0.106 (B300 check). All bundles are built through the family `build()`
  at 512 and 1024 with `fp32_layers=[0]`.
- Speed: T5, DiT and VAE engines of the bundles, random inputs, 7 interleaved
  rounds (10 calls for T5 and VAE, 30 for the DiT); median. The DiT is built
  three times per DiT variant and the median of the per-build medians is used.
  Request time = 2 x T5 + 40 x DiT + VAE.
- Quality: the bundle's T5 engine gives the prompt and negative embeddings, the
  bundle's DiT engine runs inside the diffusers pipeline (two batch 1 calls per
  step), the VAE is PyTorch fp32 for all; 20 steps, guidance 4.5. LPIPS
  (AlexNet) and PSNR against the all-PyTorch fp32 pipeline and against the
  default engines, 8 held-out prompts x 2 seeds (16 images per size and
  variant), none of them in the calibration set.
- Non-finite scan: every DiT call of the quality runs, the T5 engine on the 9
  evaluation texts plus 8 scan texts (empty, one letter, punctuation, numbers,
  German, Japanese, a prompt longer than 300 tokens, upper case), and random
  latents (std 1 and 10) and zero latents at timesteps 999, 500 and 1.

### Results

Variants, TensorRT 11.4 (x = default request time over variant request time;
LPIPS against PyTorch fp32, with the default-engine floor in the first row):

| Variant | T5 plan MiB | DiT plan MiB | x 1024, B200 / B300 | x 512, B200 / B300 | LPIPS 1024, B200 / B300 | LPIPS 512, B200 / B300 |
|---|---|---|---|---|---|---|
| default (floor) | 18190 | 1141 | 1 / 1 | 1 / 1 | 0.041 / 0.039 | 0.106 / 0.106 |
| A: T5 FP8 (shipped) | 6575 | 1141 | 1.015 / 1.015 | 1.041 / 1.040 | 0.078 / 0.080 | 0.136 / 0.136 |
| A2: T5 FP8, `wo` fp32 | 8976 | 1141 | 1.013 / 1.012 | 1.035 / 1.031 | 0.109 / 0.108 | 0.166 / 0.166 |
| B: A + DiT cross q/k/v FP8 | 6575 | 1034 | 1.050 / 1.025 | 1.053 / 1.028 | 0.118 / 0.120 | 0.196 / 0.196 |
| C: B, DiT blocks 0, 1, 26, 27 fp16 | 6575 | 1050 | 1.042 / 1.021 | 1.051 / 1.027 | 0.121 / 0.121 | 0.196 / 0.196 |
| D: DiT cross q/k/v FP8 only | 18190 | 1034 | 1.034 / 1.009 | 1.011 / 0.989 | 0.110 / 0.110 | 0.210 / 0.210 |
| B with the earlier 24-prompt DiT scales | 6575 | 1034 | not timed | not timed | 0.135 / 0.136 | 0.209 / 0.209 |

A against the default engines (not PyTorch): LPIPS 0.069 / 0.072 and PSNR 24.7
dB at 1024, 0.130 and 20.3 dB at 512 (B200 / B300). No non-finite output in any
variant. A is the shipped recipe: it has the smallest image change of the
quantized variants and the largest size gain. Adding the DiT FP8 (B) changes
the request time by -1% to +3% and raises the LPIPS 1.4x to 1.5x; keeping the
first and last two DiT blocks in fp16 (C) does not help. The 128-prompt DiT
scales (1024 only) are 0.92x to 1.45x the earlier 24-prompt ones (512 and 1024)
and give a lower LPIPS (0.118 vs 0.135 at 1024).

T5 embeddings against PyTorch fp32 (relative L2 over the valid tokens, 8
prompts and the empty prompt):

| T5 engine | plan MiB | relative error mean (max) | scan texts max | non-finite texts |
|---|---|---|---|---|
| fp32 (default) | 18190 | 0.0008 (0.0015) | 0.004 | 0 of 17 |
| FP8 | 6575 | 0.082 (0.225) | 0.249 | 0 of 17 |
| FP8, `wo` fp32 | 8976 | 0.090 (0.331) | 0.145 | 0 of 17 |
| fp16 graph (no `fp32_layers`) | 9099 | non-finite | non-finite | 17 of 17 |
| FP8 in the fp16 graph | 5227 | non-finite | non-finite | 17 of 17 |

T5 call time, ms (B200 / B300): fp32 8.69 / 7.74, FP8 5.01 / 4.40, FP8 with
`wo` fp32 5.58 / 5.11.

T5 precision reference (PyTorch only: T5 in the listed precision, DiT and VAE
fp32, the same 16 images; LPIPS / PSNR against all-fp32):

| T5 | relative error mean | LPIPS / PSNR 1024 | LPIPS / PSNR 512 |
|---|---|---|---|
| fp16 (diffusers keeps `wo` fp32) | 0.002 | 0.002 / 42.7 dB | 0.039 / 27.6 dB |
| bf16 | 0.028 | 0.042 / 27.8 dB | 0.151 / 19.2 dB |
| FP8 fake quantization (this recipe) | 0.103 | 0.080 / 24.1 dB | 0.151 / 19.8 dB |

The fake quantization matches the FP8 engine (LPIPS 0.080 vs 0.078 / 0.080).
Sensitivity (fake quantization, one group at a time): q/k/v 0.083, `wi_0` 0.040,
`wi_1` 0.063, `wo` 0.039 relative error (all groups 0.103); leaving one block,
or the first or last two blocks, unquantized gives 0.076 to 0.152. The error is
spread over all groups and blocks, so no small exclusion list brings it near the
bf16 level.

TensorRT 11.1.0.106, B300 (check): the FP8 bundle builds and runs; T5 call
7.54 to 4.22 ms, request 1.015x (1024) and 1.039x (512), LPIPS against PyTorch
fp32 0.083 at 1024 (floor 0.036) and 0.189 at 512 (floor 0.110); no non-finite
output.

The premerge case `pixart-sigma-1024-fp8-l0` (`tests/manifests`, 512 x 512, the
native runtime against the diffusers fp16 pipeline; PSNR >= 14 dB and SSIM >=
0.85, the fp16 case uses 10 dB and 0.75) passes with PSNR 18.9 / 19.7 dB and
SSIM 0.968 / 0.973 on B200 / B300 (fp16 case: 26.6 / 26.9 dB, 0.994 / 0.995).
FP8 builds with all activation scales x0.1 and x0.3 fail it (PSNR 7.5 to 9.2
dB, SSIM 0.54 to 0.69); x3 passes (17.4 / 17.9 dB, SSIM 0.95 / 0.96: e4m3 keeps
large values and loses only resolution near zero).

## FP8 of the DiT linears (study, not shipped)

FP8 self-quantization of the DiT linears was built and measured on TensorRT
11.4 (and 11.1) on B200 and B300. It is not shipped (the shipped FP8 build
quantizes only the T5 encoder, see FP8 quantization; the DiT cross-attention
q/k/v with 128-prompt scales are variants B to D there): the variants that give a
speedup (feed-forward and self-attention q/k/v linears) give 1.05x to 1.15x on
the DiT call at batch 1, but their denoiser error is 3.5x to 6x the fp16 floor
and the images move clearly away from the reference (LPIPS 0.07 to 0.20 against
0.016 to 0.04 for fp16). The only variant at the fp16 floor (cross-attention
q/k/v) gives no speedup (1.00x to 1.01x). NVFP4 was not tried. This section
records the recipe, the method and the numbers, so that the study does not have
to be repeated. All numbers come from a local study.

### Summary and decision

DiT call time at batch 1 (one of the two calls per step), TensorRT 11.4; x is
fp16 time over FP8 time. Quality is from the 11.1 study (see Method).

| Variant | x 512, B200 / B300 | x 1024, B200 / B300 | plan GiB (fp16 1.114) | step error 512 / 1024 (fp16 floor 0.0089 / 0.0085) | LPIPS 512 / 1024 (fp16 floor 0.016 / 0.041) |
|---|---|---|---|---|---|
| feed-forward (fc1, fc2) | 1.05 / 1.05 | 1.10 / 1.06 | 0.837 | 0.051 / 0.047 | 0.081 / 0.177 |
| feed-forward + self q/k/v | 1.07 / 1.07 | 1.14 / 1.09 | 0.734 | above FF alone (self q/k/v alone 0.035 / 0.037) | above FF alone (self q/k/v alone 0.089 / 0.165) |
| feed-forward + self and cross q/k/v | 1.08 / 1.07 | 1.15 / 1.09 | 0.630 | 0.070 / 0.064 (all 10 linears) | 0.094 / 0.201 (all 10 linears) |
| cross q/k/v only | 1.01 / 1.00 | 1.00 / 1.00 | 1.010 | 0.011 / 0.0095 (with cross out) | 0.041 / 0.118 (with cross out) |

No non-finite output in any FP8 engine.

Decision: do not ship FP8 for PixArt.

- Quality: every variant that moves speed has 3.5x to 6x the fp16 step error
  and an LPIPS 2x to 5x the fp16 floor. Images keep composition, colors and
  faces, but fine detail differs and rendered text is lost.
- Speed: the DiT call is only 42% to 47% GEMM time at batch 1 (the rest is
  attention, adaptive layer norm in fp32, the masked cross-attention softmax
  chain and reshapes), so even the widest variant stays under 1.15x at batch 1.
  The DiT is 93% of the end-to-end time, so the end-to-end gain is the same.
- The variant that keeps quality (cross-attention linears, about 12% of the
  GEMM FLOPs, mostly on the 300 text tokens) gives no speedup.

### Recipe that was measured

No FP8 or NVFP4 checkpoint and no official quantization config exists for
PixArt-Sigma. The starting point was the usual DiT pattern (attention q/k/v/out
and feed-forward linears quantized; embeddings, adaptive layer norm, `norm_out`
and `proj_out` kept), then narrowed by a per-projection and per-block
sensitivity sweep.

| Choice | Decision |
|---|---|
| Quantized (per block, 28 blocks) | groups from: feed-forward `ff.net.0.proj`, `ff.net.2`; self-attention `attn1.to_q/k/v`; cross-attention `attn2.to_q/k/v` (and `attn2.to_out.0` on 11.1 only) |
| Kept fp16 | patch embedding, timestep and caption embeddings, adaptive layer norm (fp32), attention matmuls and softmax, `attn1.to_out.0`, `norm_out`, `proj_out`, T5 encoder, VAE decoder |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static, per tensor, max calibration on the PyTorch model (diffusers) over the 20 denoising steps of calibration prompts, at the target resolution |
| Graph | `input -> Quantize -> Dequantize(fp16) -> MatMul`, weight `FP8 constant -> Dequantize(fp16)` |
| Dequantize type | fp16: with fp32 Dequantize (and fp32 MatMul plus a cast) the FP8 GEMM writes fp32 and a separate kernel adds the bias and casts, so the feed-forward variant gives 1.00x (512) and 1.04x (1024) (TensorRT 11.1, B200) |

Variants that did not help:

| Variant | Result |
|---|---|
| keep blocks 0 to 3 in fp16 | LPIPS 0.081 to 0.069 (512), 0.177 to 0.134 (1024); still 2x to 3x the floor |
| percentile and MSE-optimal activation clipping | no gain; the MSE-optimal clip is 1.0x max for most layers |
| builder optimization level 3 | same picture as level 1 |
| `attn2.to_out.0` in FP8 on TensorRT 11.4 | build fails ("Could not find any implementation"); on 11.1 it builds and gives 0.98x to 1.00x |

### Method

- GPUs: B200 and B300, one GPU per job; TensorRT 11.4.0.106 (target) and
  11.1.0.106.
- Speed: a standalone DiT engine with the family's graph (the same layers as the
  family builder, with an optional batch dimension), random inputs, builder
  optimization level 1. All variants of one configuration are built in the same
  job, then timed in 7 interleaved rounds of 30 calls; the median is reported.
- Quality (TensorRT 11.1, B200, and PyTorch fake quantization): 20 steps,
  guidance 4.5. Step error is the relative L2 error of the guided noise
  prediction against fp32 PyTorch, teacher-forced on the fp32 trajectory.
  LPIPS and PSNR compare the final images with fp32 PyTorch images on held-out
  prompts (4 to 6 per configuration, so LPIPS has noise). The 512 x 512 results
  use `PixArt-alpha/PixArt-Sigma-XL-2-512-MS`: the 1024 checkpoint at 512 px is
  outside its training resolution (fp16 floor 4x higher, degraded images even
  in fp32) and hides the real sensitivity. The fake-quantization step error and
  LPIPS match the TensorRT engines to two digits.
- Non-finite scan: all FP8 timing engines and the quality runs.

### Results

Speed, DiT call ms, TensorRT 11.4 (FF = feed-forward, x = fp16 time over FP8
time):

| GPU | Size, batch | fp16 | FF | FF + self q/k/v | FF + self and cross q/k/v | cross q/k/v only |
|---|---|---|---|---|---|---|
| B200 | 512, 1 | 4.095 | 3.911 (1.05) | 3.840 (1.07) | 3.786 (1.08) | 4.058 (1.01) |
| B200 | 1024, 1 | 11.487 | 10.463 (1.10) | 10.086 (1.14) | 10.011 (1.15) | 11.438 (1.00) |
| B300 | 512, 1 | 3.871 | 3.696 (1.05) | 3.603 (1.07) | 3.613 (1.07) | 3.907 (1.00) |
| B300 | 1024, 1 | 10.181 | 9.625 (1.06) | 9.374 (1.09) | 9.327 (1.09) | 10.150 (1.00) |

The cross q/k/v only column comes from a second job with its own fp16
reference (B200 4.110 / 11.488 ms, B300 3.924 / 10.189 ms).

Batch 2 (the conditional and unconditional calls in one engine call; the
family runs them as two batch 1 calls), ms per image, TensorRT 11.4:

| GPU | Size | fp16 | FF | FF + self q/k/v | FF + self and cross q/k/v |
|---|---|---|---|---|---|
| B200 | 512 | 3.029 | 2.884 (1.05) | 2.806 (1.08) | 2.541 (1.19) |
| B200 | 1024 | 12.147 | 10.978 (1.11) | 10.527 (1.15) | 9.700 (1.25) |
| B300 | 512 | 2.807 | 2.653 (1.06) | 2.595 (1.08) | 2.335 (1.20) |
| B300 | 1024 | 10.701 | 9.681 (1.11) | 9.390 (1.14) | 8.642 (1.24) |

At 512, batching the pair without FP8 is already 1.35x to 1.38x per image (4.095
to 3.029 ms on B200, 3.871 to 2.807 ms on B300).

TensorRT 11.1, batch 1 (cross column: q/k/v and out):

| GPU | Size | fp16 | FF | FF + self q/k/v | FF + self and cross q/k/v | cross q/k/v/out |
|---|---|---|---|---|---|---|
| B200 | 512 | 4.143 | 3.940 (1.05) | 3.872 (1.07) | 3.829 (1.08) | 4.176 (0.99) |
| B200 | 1024 | 11.150 | 10.385 (1.07) | 10.118 (1.10) | 10.009 (1.11) | 11.321 (0.98) |
| B300 | 512 | 3.920 | 3.751 (1.05) | 3.629 (1.08) | 3.582 (1.09) | 3.992 (0.98) |
| B300 | 1024 | 10.178 | 9.506 (1.07) | 9.407 (1.08) | 9.365 (1.09) | 10.162 (1.00) |

Plan size: 1.114 GiB fp16, 0.837 FF, 0.734 FF + self q/k/v, 0.630 widest,
1.010 cross q/k/v.

Quality per projection group (TensorRT 11.1 study; step error mean (max)):

| Checkpoint at size | Variant | step error | LPIPS | PSNR dB |
|---|---|---|---|---|
| 512-MS at 512 | fp16 floor | 0.0089 (0.026) | 0.016 | 33.6 |
| | FF | 0.051 (0.17) | 0.081 | 26.2 |
| | FF without blocks 0 to 3 | 0.047 | 0.069 | 27.1 |
| | self q/k/v | 0.035 | 0.089 | 26.1 |
| | self q/k/v without blocks 0 to 3 | 0.021 | 0.075 | 26.6 |
| | cross q/k/v/out | 0.011 (0.030) | 0.041 | 28.6 |
| | all 10 linears | 0.070 (0.23) | 0.094 | 26.1 |
| 1024-MS at 1024 | fp16 floor | 0.0085 (0.024) | 0.041 | 29.1 |
| | FF | 0.047 (0.16) | 0.177 | 22.2 |
| | FF without blocks 0 to 3 | 0.042 | 0.134 | 23.1 |
| | self q/k/v | 0.037 | 0.165 | 21.5 |
| | cross q/k/v/out | 0.0095 (0.027) | 0.118 | 24.2 |
| | all 10 linears | 0.064 (0.23) | 0.201 | 20.3 |

TensorRT engine check (batch 2 engines, 1024, 4 prompts): LPIPS against fp32
PyTorch 0.040 fp16, 0.161 FF, 0.198 all linears except `attn1.to_out.0`; step
error 0.0083, 0.0476, 0.0635, equal to the fake-quantization numbers.

fp16 DiT call time split at batch 1 (TensorRT 11.1, B200, CUDA profiler):

| Size | Total ms | GEMM | fused self-attention | other (adaptive layer norm, GELU, cross-attention softmax chain, reshapes) |
|---|---|---|---|---|
| 512 | 4.17 | 2.10 (47%) | 0.53 (12%) | 1.87 (41%) |
| 1024 | 11.3 | 4.74 (42%) | 3.04 (27%) | 3.51 (31%) |

The masked cross-attention runs as a decomposed softmax chain: 0.88 ms (21% of
the call) at 512 and 1.09 ms (10%) at 1024. End to end (20 steps, two DiT calls
per step), the DiT is 93% of the time; T5 is 1% to 3% and the VAE decoder 7.0
ms (512) and 27.1 ms (1024). FP8 of T5 (now shipped) gives 1.5% to 4% end to
end; its gain is size.

### Why there is no fair gain

- The error comes from FP8 rounding noise that the 28 blocks and guidance
  amplify, not from the scale choice: per-step activation ranges vary only 0.4x
  to 0.7x of the max, and clipping did not help.
- The linears that carry the GEMM time (feed-forward, self q/k/v) carry the
  error; the insensitive cross-attention linears are a small share of the time.
- Half of the DiT call is not GEMM time, so the ceiling with all linears 2x
  faster is about 1.3x.

### NVFP4 (not tried)

FP8 already moves the images too far; NVFP4 has fewer mantissa bits and was not
built.

### What was not tried

| Item | Note |
|---|---|
| Per-timestep activation scales, SmoothQuant, quantization-aware tuning | not measured |
| Convolution FP8 of the VAE decoder | the VAE is a small share (7.0 ms of 184 ms at 512, 27 ms of 500 ms at 1024) |
| H100, the native runtime with an FP8 bundle | not measured |

### When to revisit

- A recipe that keeps the feed-forward and self-attention error near the fp16
  floor (for example per-timestep scales or a quantization-aware checkpoint).
- Faster levers that need no FP8: one batch 2 DiT call for the guidance pair
  (1.35x to 1.38x per image at 512) and a fused masked cross-attention (up to
  21% of the 512 call).
