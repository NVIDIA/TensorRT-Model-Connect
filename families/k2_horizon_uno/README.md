# K2-Horizon-7B-Uno

C11 and C++17 callers can pass raw UTF-8, the published single-user high-reasoning
chat template, or pretokenized IDs. Token-ID input must already include any
prompt framing. The result contains the complete generated suffix and decoded
text. The original `text_generation` bundles and native interface remain usable.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity still applies after formatting.

This family builds `IFM/K2-Horizon-7B-Uno` for `text_continuation` v1.0: the
K2-Horizon-7B base (bf16) plus the Uno conditional LoRA adapter, as one dynamic
TensorRT engine that takes 1 to 8 rows per call and a per-row `lora_mask`. Rows
with mask 1 apply the adapter (draft rows); rows with mask 0 run the base model
(prompt, verify and autoregressive rows). Decode is greedy linear speculative
decoding: per cycle one draft call (`[seed, 7 noise tokens]`, mask
`[0, 1, ..., 1]`) and one verify call (8 rows, mask 0). The committed output
equals greedy autoregressive decoding of the base model. The manifest builds the
model in bf16 with `max_sequence_length` 256. Batch size is 1.
`--quantization fp8` builds the FP8 variant described below; the default stays
unquantized.

## Engine profiles and CUDA graph

The engine has two optimization profiles over the same weights. Profile 0
takes one `lora_mask` value per row and runs the LoRA branch; profile 1 takes
an empty `lora_mask` and gives the LoRA GEMMs no rows. The native runtime
deserializes the engine once, keeps one execution context per profile on the
same KV cache, and sends a call to profile 0 only when its mask has a nonzero
value (draft calls). Prompt, verify and autoregressive calls (mask all 0) use
profile 1; their logits and K/V are bit-identical to the same call with an
all-0 mask on profile 0 and on the single-profile engine of earlier versions.
Draft calls on profile 0 run the LoRA rows through other GEMM kernels than
before, so draft logits differ in the last bits (max abs 0.4 to 1.8 on one
test call). This changes only which draft tokens are proposed at near ties;
the committed tokens are the verify argmax and did not change on any measured
prompt (48 of 48 runs; 3150 to 3162 forwards against 3156). Bundles built
before this change have one profile and must be rebuilt.

The draft context replays a CUDA graph (8 rows in every cycle except the
last). The base context runs without a graph: its row count changes in every
request (prompt chunks of 8, k and 1 rows, then verify blocks), and a recapture
(2 to 13 ms) costs more than a replay saves (about 0.2 ms per call).

One call, 8 rows, `max_sequence_length` 256, TensorRT 11.4, ms (in brackets:
1024):

| Call | B200 before | B200 now | B300 before | B300 now |
|---|---|---|---|---|
| Draft (mask `[0, 1, ..., 1]`) | 5.51 (5.64) | 4.73 (4.88), graph | 5.06 (5.12) | 4.91 (5.00), graph |
| Verify or prompt (mask all 0) | 5.51 (5.63) | 4.53 (4.59) | 5.04 (5.12) | 4.16 (4.18) |
| 1 row (AR, last prompt row) | 5.61 | 4.56 | 5.13 | 4.13 |

Native runtime, 16 chat prompts x 3 rounds, 128 new tokens, greedy, same
tokens as before on every run: speculative decode 141.6 -> 151.6 tokens/s
(B200, 1.07x) and 148.9 -> 151.6 (B300, 1.02x); prompt time per request 26.6
-> 22.2 ms and 24.2 -> 20.6 ms; autoregressive mode 1.16x on both GPUs. The
end-to-end gain is smaller than the per-call gain because the host side of a
call (copy of the float32 logits and the argmax over 8 x 250624 values on the
CPU, about 7 ms per 8-row call) is longer than the engine time.

## FP8 quantization

`--quantization fp8` self-quantizes the base projections of the original bf16
checkpoint at build time (the LoRA branch stays bf16). The default build stays
bf16. With the native runtime, speculative decode is 1.06x (B200) and 1.04x
(B300) of bf16 and the bundle is 35% smaller (17.45 to 11.39 GiB). The quality
loss is borderline but measured: KL to Transformers bf16 3.5x that of the bf16
engine, top-1 93.0% (bf16 engine 97.1%), the same ARC-Easy score, and FP8 output
differs from bf16 output on most longer answers (section 3).

Supported checkpoints: `IFM/K2-Horizon-7B-Uno` at
`ec92bbd768f4a404319625204544782e3377bcd7` with the base `IFM/K2-Horizon-7B`
at `586b03f0fd1fbbf2f13eeafc33749e95ae34dd10` (manifest revisions). Another
checkpoint fails the FP8 build with a clear error until its scales are
calibrated with `calibrate_fp8_scales.py`; an already quantized checkpoint and
quantizations other than `fp8` are refused.

Checkpoints on the Hub:

| Repo | Format | Used |
|---|---|---|
| `IFM/K2-Horizon-7B-FP8` (publisher, base only) | compressed-tensors FP8, 128 x 128 block weight scales, dynamic per-group activations | no: the block-scale format does not build in this family; used only as the recipe source (every Linear except `lm_head` in FP8) |
| `ProCreations/K2-Horizon-7B-Uno-NVFP4` (community) | ModelOpt NVFP4 W4A4 base (every Linear except `lm_head`) plus a bf16 adapter | no: not an official checkpoint, and every layer is NVFP4 |
| `nvidia/*` | none for the base or for Uno | - |

### 1. Recipe

Same recipe as the k2_horizon FP8 build (#2021). Only the base matmul of each
conditional projection is quantized; the LoRA branch stays bf16:

```
activation -> Quantize(FP8) -> Dequantize(bf16) -> MatMul <- Dequantize(bf16) <- FP8 weight constant
activation -> LoRA A (bf16) -> LoRA B (bf16) -> x scale x lora_mask -> add
```

| Choice | Decision | Reason |
|---|---|---|
| Quantized projections | base q, k, v, o, gate, up, down of layers 2 to 35 (237 projections) | As k2_horizon. |
| Kept bf16 | layers 0 and 1, `layer.35.w_down` (input amax 73x the median), LoRA A and B, embedding, norms, `lm_head` | As k2_horizon; outlier rule (input scale above 20x the median of the same projection). |
| Weight scale | per tensor, amax / 448, at build time | From the bf16 base. |
| Activation scale | static, per tensor | ModelOpt `FP8_DEFAULT_CFG` on the base plus the conditional LoRA wrapper (LoRA quantizers off). 512 samples (Nemotron chat, code, math, STEM and cnn_dailymail), each fed as `ids + 7 noise rows` and `ids[:half] + 7 noise rows`, so both verify and draft rows are seen. |
| Dequantize type | bf16 | No non-finite value in the scans (section 3). |
| Dual-GEMM fusion | off | As k2_horizon. |
| Scale table key | model config plus a fingerprint of the base and adapter weights | A missing scale is a build error. |

Draft rows (mask 1) have smaller input amax than verify rows: median ratio
0.80 (MLP 0.43); 7 of 252 inputs are larger on draft rows, at most 2.55x
(`w_o`). Re-running the calibration reproduces all 252 entries exactly. The
calibration samples are disjoint from the evaluation data below.

### 2. Speed and size

Native runtime, TensorRT 11.4, `max_sequence_length` 256, 16 chat prompts x
128 new tokens, greedy linear speculative decode, two interleaved bf16 / FP8
runs of 2 rounds each per GPU; decode tokens/s of the best round, mean of the
two runs.

| GPU | bf16 tokens/s | FP8 tokens/s | Ratio | Base call (verify, prompt) | Draft call (LoRA, CUDA graph) | Forwards | Prompt time |
|---|---|---|---|---|---|---|---|
| B200 | 151.2 | 160.5 | 1.06x | 4.62 -> 3.66 ms | 5.37 -> 4.75 ms | 2100 -> 2120 | 10.3 -> 8.7 ms |
| B300 | 150.4 | 156.7 | 1.04x | 4.23 -> 3.55 ms | 5.69 -> 5.26 ms | 2100 -> 2120 | 9.5 -> 8.5 ms |

Bundle: 17.45 GiB (bf16) to 11.39 GiB (FP8), -35%. The FP8 GEMMs shorten each
call by 13% to 21%; the end-to-end gain is smaller because the host side of a
call (logits copy and argmax over 8 x 250624 values) does not change and FP8
lowers draft acceptance (1% more forwards here, 4% in the 40-chat set below).

### 3. Quality

TensorRT 11.4, B300, `max_sequence_length` 1024, Python harness that calls the
engine; reference Transformers bf16 (`trust_remote_code`).

| Engine | KL mean / p99 | Top-1 | Perplexity (Transformers 28.28) | ARC-Easy (Transformers 291/300) | Tokens per forward | Non-finite prompts |
|---|---|---|---|---|---|---|
| bf16 | 0.0051 / 0.095 | 97.1% | 28.25 | 291 | 1.552 | 0 |
| FP8 | 0.0179 / 0.160 | 93.0% | 28.39 | 291 (same choice 297/300) | 1.488 | 0 |

KL and top-1: wikitext-2, 5080 positions, KL(Transformers bf16, engine) per
token, top-1 = engine argmax equals the Transformers argmax. Tokens per forward:
40 held-out chats x 128 tokens. Non-finite scan: 200 held-out prompts, prefill
and speculative decode up to 64 tokens (about 15600 calls, draft and verify
rows), NaN and Inf in logits and KV cache.

The quality loss is borderline and was accepted: greedy speculative output of
FP8 equals the bf16 engine on 6 of 32 native runs (16 prompts, 128 tokens) and
on 1060 of 5120 tokens of the 40 chats; answers stay on topic (ARC-Easy and
perplexity unchanged within 0.5%). TensorRT 11.1 (B200, study at `e49bff01`):
FP8 builds, KL 0.0181, no NaN.

Scale sensitivity (native runtime, 16 prompts, B200 and B300): all activation
scales x0.1 or x0.3 change every answer (x0.1 gives repeated punctuation);
x3 behaves like the calibrated scales (3 of 16 answers equal to bf16, manifest
case unchanged), because e4m3 only loses resolution near zero.

### 4. Premerge check

The premerge case `k2-horizon-7b-uno-fp8-linear-psi-spec-l0` builds the FP8
bundle and runs the native runtime on the manifest prompt with speculative
decode. It must keep the first 8 reference tokens, end with the expected
answer "OK" and commit 26 tokens in fewer forwards than tokens. Measured on
B200 and B300: all 26 tokens equal the Transformers bf16 reference, 18
forwards. Builds with all scales x0.1 or x0.3 fail it (0 equal prefix tokens;
x0.3 answers "Okay, I know the user wants me to ..."); x3 passes.

### 5. NVFP4 (measured, not shipped)

NVFP4 for the MLP (gate, up, down of layers 2 to 35), FP8 elsewhere as in the
recipe, dual-GEMM fusion on. Measured before the engine profiles and the CUDA
graph (base `e49bff01`), with a Python host loop.

| Item | bf16 | NVFP4 MLP | Change |
|---|---|---|---|
| Plan size | 17837 MiB | 9515 MiB | -47% |
| 8-row call, CUDA graph, `max_sequence_length` 256 to 4096, B200 / B300 | - | - | 1.27x to 1.35x / 1.11x to 1.14x |
| Tokens per forward, B200 / B300 | 1.552 | 1.41 / 1.44 | -9% / -7% |
| Host-loop speculative decode, B200 / B300 | 250 to 258 / 280 to 281 tok/s | 179 / 181 tok/s | 0.69x to 0.72x / 0.64x |
| KL mean (B200) | 0.0052 | 0.092 | 5x FP8 |
| Top-1 / perplexity (B200) | 97.4% / 28.25 | 84.0% / 30.05 | worse |
| Manifest case | pass | fails on B300 | - |

Not shipped: the quality loss is large and speculative decode is slower.

### 6. Found on the way (main, independent of FP8; not fixed here)

1. Addressed (see "Engine profiles and CUDA graph"): the native runtime did
   not use CUDA graphs, and the LoRA branch ran for prompt and verify calls
   whose mask is all 0 (19% to 23% of a call).
2. The FP8 call gain mostly appears on base calls (verify and prompt, 1.19x to
   1.26x); draft calls keep the bf16 LoRA branch (1.08x to 1.13x).
3. TensorRT 11.4 stream assignment fails for some FP8 graphs of this family
   (`[MS] Multi stream is disabled because the stream assignment failed`).
   Without a CUDA graph the multi-stream plans are 1.3x to 1.5x slower than
   bf16 (0.68x to 0.78x), although they are the fastest plans in a graph.
4. Speculative decode equals the engine's own greedy autoregressive output on
   13 of 14 prompts only (bf16): 8-row and 1-row calls differ in the last bits,
   which changes the argmax at near ties.

### 7. When to revisit

- TensorRT assigns auxiliary streams to the FP8 graph reliably: FP8 layouts
  with more FP8 layers were 1.09x to 1.35x faster per call in a CUDA graph.
- Faster host-side logits handling, so the per-call FP8 gain reaches end to
  end.
- FP8 or NVFP4 for the LoRA branch (about 20% of a draft call, bf16 now).
