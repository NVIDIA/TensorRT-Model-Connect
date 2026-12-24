# Mellum

This family builds `JetBrains/Mellum2.1-12B-A2.5B-Thinking` (`model_type`
`mellum`) for `text_continuation`: a 28-layer decoder with grouped-query
attention (sliding and full layers) and a routed MoE in every layer (64
experts, top-8, about 2.5B active of 12B parameters). The engine decodes one
token per step with a fixed KV profile (`max_sequence_length` 2 to 1024,
default 128); the native runtime feeds the prompt token by token and decodes
greedily. Batch 1, one GPU.

## Precision

The default precision is `bf16`; `precision="fp32"` is still supported.

| Part | `bf16` (default) | `fp32` |
|---|---|---|
| Attention q/k/v/o, experts, embedding and `lm_head` | bf16 weights and GEMMs | fp32 |
| Router, norms, residual stream, attention scores | fp32 | fp32 |
| KV cache | fp32 | fp32 |

The checkpoint is bf16, so the bf16 weights are the original values. The
eight selected experts are picked with one Gather per projection: with these
small experts it is faster than one dynamic slice per expert (bf16 decode
4.07 vs 4.83 ms on B200 and 4.06 vs 5.46 ms on B300). The native runtime keeps
the KV cache on the GPU between steps; only the logits row goes to the host.

Results: `max_sequence_length` 128 (the manifest config), TensorRT 11.5.
Decode is one engine step at position 64, median of interleaved rounds in one
job per GPU. The native request is the `trtmc` runtime with the prompt
`def add(a, b): ...` and 64 new tokens. Quality is teacher-forced over 6096
held-out tokens (16 cnn_dailymail validation, 16 wikitext-2 test and 16 Python
standard library windows of 128 tokens) against the PyTorch model: KL(reference
|| engine) per token and top-1 agreement.

| GPU | Decode fp32 (before) | Decode bf16 | Native request before / after |
|---|---|---|---|
| B200 | 5.54 ms | 4.07 ms (1.36x) | 841 / 373 ms (2.26x) |
| B300 | 5.54 ms | 4.06 ms (1.37x) | 958 / 367 ms (2.61x) |

"Before" is the fp32 engine with a runtime that copied the whole KV cache to
the host and back every step.

| Engine | KL vs PyTorch BF16 mean / p99 | Top-1 vs BF16 | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 | Perplexity |
|---|---|---|---|---|---|
| fp32 | 0.016 / 0.17 | 94.8 % | 0.0000 / 0.0001 | 100 % | 15.39 |
| bf16 (default) | 0.016 / 0.17 | 94.7 % | 0.0062 / 0.083 | 96.9 % | 15.44 |

- PyTorch BF16 against PyTorch FP32 is KL 0.016 with 94.8 % top-1; the bf16
  engine is closer to FP32 than PyTorch BF16 is (it keeps the router, norms and
  attention scores in fp32). PyTorch perplexity: 15.41 (BF16), 15.39 (FP32).
- Plan size: 22.6 GiB (bf16), 45.3 GiB (fp32).
- NaN scan: no non-finite logit (held-out runs, greedy prompts to the full
  profile, 128-token runs of random, the largest, one repeated and
  repeated-sentence token ids).
- E2E: `mellum2.1-12b-thinking-bf16` (premerge) is teacher-forced: the
  bundle's engine is fed the FP32 `transformers` greedy tokens of 7 prompts
  (64 tokens each, 448 steps) and must pick the FP32 token on at least 95 % of
  the steps with a mean KL(FP32 || engine) of at most 0.005 (measured 0.996 /
  0.0006 on B200 and B300, TensorRT 11.5); the native runtime must pick the
  engine's token while its greedy text follows FP32. A free-running bf16 text
  may leave the FP32 text after one near tie, so it is not compared token by
  token. `mellum2.1-12b-thinking` (fp32, premerge) matches the FP32
  `transformers` greedy tokens exactly.

## Quantization

`quantization="fp8"` quantizes the routed experts of the original BF16
checkpoint at build time, on top of the default bf16 build;
`--quantization fp8 --precision fp32` stops with an error.

```python
BuildRequest(
    model_dir=...,
    output_path="mellum2.1-12b-thinking-fp8.bundle",
    family="mellum",
    task="text_continuation",
    precision="bf16",
    max_sequence_length=128,
    quantization="fp8",
)
```

Recipe (W8A8, static per-tensor scales):

- No ModelOpt FP8 checkpoint of Mellum exists; the community FP8 exports use
  per-channel weight scales and dynamic per-token activations
  (compressed-tensors), which TensorRT cannot run as an FP8 GEMM, so the
  weights are quantized from the BF16 checkpoint instead.
- Quantized: the fused gate/up projection of all 64 experts of every layer
  (about 61 % of the weights). One weight scale per layer, `max(abs(w)) /
  448`. Activation scales `amax / 448` were calibrated once with
  `calibrate_fp8_scales.py` (BF16 model in PyTorch, 384 cnn_dailymail
  training articles and 111 Python standard library modules, 512 or 1024
  tokens each, the largest expert input per layer) and are stored in
  `fp8_activation_scales.json`.
- Not quantized: the expert down projection, attention, the router, the
  embedding, `lm_head` and the norms. Measured and not kept: FP8 down
  projections as well (KL to FP32 0.040 instead of 0.030, 0.79x of bf16 decode
  on B300 because the FP8 Gather of the second stack is slow there; the
  last-layer down input also has an amax 400 times the median), and FP8
  attention q/k/v/o on top (KL +64 %, no decode gain).
- Graph: the eight selected experts are gathered from a constant of FP8 grid
  values, then `Quantize(1.0)` and `Dequantize(scale)` to bf16; TensorRT
  stores the gate/up experts as FP8 and runs the batched expert matmul as an
  FP8 GEMM (84 FP8 layers in the plan).

Results against the default bf16 build: TensorRT 11.5, `max_sequence_length`
128, same setup as above, one job per GPU.

| GPU | Decode bf16 / FP8 | Native request bf16 / FP8 |
|---|---|---|
| B200 | 4.23 / 3.98 ms (1.06x) | 373 / 351 ms (1.06x) |
| B300 | 4.15 / 4.44 ms (0.93x) | 364 / 387 ms (0.94x) |

| Engine | KL vs PyTorch BF16 mean / p99 | Top-1 vs BF16 | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 | Perplexity |
|---|---|---|---|---|---|
| bf16 (default) | 0.016 / 0.17 | 94.7 % | 0.0062 / 0.083 | 96.9 % | 15.44 |
| FP8 (expert gate/up) | 0.032 / 0.34 | 92.8 % | 0.030 / 0.32 | 92.5 % | 15.47 |
| FP8, gate/up and down (down of layer 27 bf16) | 0.044 / 0.44 | 90.9 % | 0.040 / 0.41 | 91.4 % | 15.25 |

- Size: plan 15.8 GiB (FP8), 22.6 GiB (bf16). On B300 FP8 decodes slower
  than bf16 (the FP8 expert Gather runs at half the B200 speed there) and is
  kept for the smaller plan.
- NaN scan: no non-finite FP8 logit on B200 or B300 (same inputs as above).
- E2E (`mellum2.1-12b-thinking-fp8`, premerge): the same teacher-forced
  check as bf16 with top-1 agreement of at least 95 % and a mean
  KL(FP32 || engine) of at most 0.006. Measured 0.984 / 0.0026 on B200 and
  B300 (TensorRT 11.5); activation scales x0.3 give 0.975 / 0.0146 and x0.1
  give 0.708 / 1.09 (both fail).

### NVFP4 (measured, not shipped)

NVFP4 W4A4 of the expert gate/up projections (block-16 e4m3 scales, every
expert in one batched GEMM, the eight selected rows picked after it; down
projection bf16) decodes 1.03x (B200) and 1.15x (B300) faster than FP8 with a
12.7 GiB plan, but its KL to FP32 is 0.146 (4.9x FP8, top-1 84.3 %,
perplexity 16.29), above the 2x quality limit for NVFP4. With the down
projections in NVFP4 as well the KL is 0.220.
