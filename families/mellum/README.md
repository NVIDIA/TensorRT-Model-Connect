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
