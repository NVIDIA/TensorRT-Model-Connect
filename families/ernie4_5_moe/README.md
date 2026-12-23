# ERNIE 4.5 MoE

This family builds `baidu/ERNIE-4.5-21B-A3B-Thinking` (`model_type`
`ernie4_5_moe`) for `text_continuation`: 28 decoder layers with grouped-query
attention (20 query heads, 4 KV heads), one dense SwiGLU layer (layer 0) and
27 MoE layers (64 routed experts, top-6 with softmax scores and a correction
bias, plus 2 shared experts), about 3B active of 21.8B parameters. The engine
decodes one token per step with a fixed KV profile (`max_sequence_length` 2 to
1024, default 128); the native runtime feeds the prompt token by token and
decodes greedily. Batch 1, one GPU.

## Precision

The default precision is `bf16`; `precision="fp32"` is still supported.

| Part | `bf16` (default) | `fp32` |
|---|---|---|
| Attention q/k/v/o, dense MLP, shared and routed experts, embedding and `lm_head` | bf16 weights and GEMMs | fp32 |
| Router and its correction bias, norms, residual stream, attention softmax | fp32 | fp32 |
| KV cache | fp32 | fp32 |

The checkpoint is bf16, so the bf16 weights are the original values. The six
selected experts are picked with one dynamic slice each from the expert stack
(both precisions).

Results: `max_sequence_length` 128 (the manifest config), TensorRT 11.5. Decode
is one engine step at position 64 plus the device KV copies, median of 9
interleaved rounds. The request is `The capital of France is` plus 64 greedy
tokens through the engine with a host argmax per token. Quality is
teacher-forced over 6096 held-out tokens (24 wikitext-2 test windows and 24 cnn_dailymail validation
articles of 128 tokens) against the PyTorch model: KL(reference || engine) per
token and top-1 agreement.

| GPU | Decode before (fp32, Gather) | Decode bf16, Gather | Decode bf16 (default) | Request before / after |
|---|---|---|---|---|
| B200 | 10.98 ms | 8.98 ms | 5.80 ms (1.89x) | 763 / 405 ms (1.88x) |
| B300 | 10.51 ms | 8.69 ms | 6.33 ms (1.66x) | 732 / 441 ms (1.66x) |

"Before" is the fp32 engine that picked the experts with one Gather per
projection. Picking the experts with slices instead of a Gather gives 1.4x to
1.55x by itself in bf16 (a Gather over the 64-expert stack was about half of
the fp32 decode step).

| Engine | KL vs PyTorch BF16 mean | Top-1 vs BF16 | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 | Perplexity |
|---|---|---|---|---|---|
| fp32 | 0.0090 | 95.9 % | 0.0000 / 0.000 | 100 % | 43.99 |
| bf16 (default) | 0.0102 | 96.2 % | 0.0060 / 0.078 | 96.4 % | 43.96 |

- PyTorch BF16 against PyTorch FP32 is KL 0.0090 with 95.9 % top-1 (perplexity
  44.32 vs 43.99); the bf16 engine is as close to PyTorch FP32 as PyTorch BF16.
- fp16 weights and GEMMs were also measured: KL vs FP32 0.0036, decode 5.87 ms
  (B200) and 5.83 ms (B300); bf16 is kept because it holds the checkpoint
  values without a range risk.
- Plan size: 40.7 GiB (bf16), 81.3 GiB (fp32).
- fp32 also gains from the slices: decode 7.89 ms (B200) and 7.82 ms (B300),
  request 550 / 545 ms.
- NaN scan: no non-finite logit (held-out runs, 4 greedy prompts to the full
  profile, 128-token runs of random, the largest, one repeated and
  repeated-sentence token ids).
- E2E: `ernie4.5-21b-thinking-bf16` (premerge) is teacher-forced: the bundle's
  engine is fed the FP32 `transformers` greedy tokens of 7 prompts (48 tokens
  each, 336 steps) and must pick the FP32 token on at least 92 % of the steps
  with a mean KL(FP32 || engine) of at most 0.05 (measured 96.7 % / 0.019 on
  B200 and 96.7 % / 0.020 on B300, TensorRT 11.5); the native runtime must
  pick the engine's token while its greedy text follows FP32.
  `ernie4.5-21b-thinking` (fp32, premerge) matches the FP32 `transformers`
  greedy tokens exactly.
