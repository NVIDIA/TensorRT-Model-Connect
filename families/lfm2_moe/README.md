# LFM2 MoE

This family builds `LiquidAI/LFM2.5-24B-A2B` (`model_type` `lfm2_moe`) for
`text_continuation`: a hybrid decoder with 40 layers, 30 short-convolution
blocks and 10 grouped-query attention blocks, two dense SwiGLU layers and 38
routed MoE layers (64 experts, top-4 with sigmoid scores and an expert bias,
about 2B active of 24B parameters). The engine decodes one token per step with
a fixed state profile (`max_sequence_length` 2 to 1024, default 128); the
native runtime feeds the prompt token by token and decodes greedily with the
checkpoint's repetition penalty. Batch 1, one GPU.

## Precision

The default precision is `bf16`; `precision="fp32"` is still supported.

| Part | `bf16` (default) | `fp32` |
|---|---|---|
| Attention q/k/v/o, conv in/out, dense MLP, experts, embedding and `lm_head` | bf16 weights and GEMMs | fp32 |
| Router, norms, residual stream, attention softmax, conv taps | fp32 | fp32 |
| KV cache and conv state | fp32 | fp32 |

The checkpoint is bf16, so the bf16 weights are the original values. The four
selected experts are picked with one dynamic slice each (one device-to-host
copy of the expert ids per MoE layer). The native runtime keeps the KV cache
and conv state on the GPU between steps; only the logits row goes to the host.

Results: `max_sequence_length` 128 (the manifest config), TensorRT 11.4. Decode
is one engine step at position 64 plus the device state copies, median of 9
interleaved rounds. The native request is the `trtmc` runtime with the prompt
`The capital of France is` and 64 new tokens. Quality is teacher-forced over 6096 held-out tokens
(32 wikitext-2 test windows and 16 cnn_dailymail test chat samples of 128
tokens) against the PyTorch model: KL(reference || engine) per token and top-1
agreement.

| GPU | Decode before (fp32, Gather) | Decode fp32 | Decode bf16 | Native request before / after |
|---|---|---|---|---|
| B200 | 8.05 ms | 6.62 ms | 5.00 ms (1.61x) | 706 / 359 ms (1.97x) |
| B300 | 7.78 ms | 6.61 ms | 4.84 ms (1.61x) | 694 / 366 ms (1.90x) |

"Before" is the fp32 engine that picked the experts with one Gather per
projection and a runtime that copied the whole KV cache and conv state to the
host and back every step. That copy cost 1.9 ms per step at
`max_sequence_length` 128 and about 10 ms per step at 1024 (B200 and B300).
TensorRT 11.1 (B200): decode 8.14 -> 4.96 ms.

| Engine | KL vs PyTorch BF16 mean / p99 | Top-1 vs BF16 | KL vs PyTorch FP32 mean / p99 | Top-1 vs FP32 |
|---|---|---|---|---|
| fp32 | 0.081 / 0.98 | 87.8 % | 0.0045 / 0.056 | 99.2 % |
| bf16 (default) | 0.084 / 1.05 | 87.8 % | 0.054 / 0.77 | 90.3 % |

- PyTorch BF16 against PyTorch FP32 is already KL 0.081 with 87.7 % top-1:
  this model reacts strongly to any precision change. The bf16 engine is as
  close to PyTorch BF16 as the fp32 engine (0.084 vs 0.081).
- Plan size: 44.7 GiB (bf16), 89.3 GiB (fp32).
- NaN scan: no non-finite logit (held-out runs, 4 greedy prompts to the full
  profile, 128-token runs of random, the largest, one repeated and
  repeated-sentence token ids).
- E2E: `lfm2.5-24b-a2b-bf16` (premerge) is teacher-forced: the bundle's
  engine is fed the FP32 `transformers` greedy tokens of 7 prompts (64 tokens
  each, 448 steps) and must pick the FP32 token on at least 85 % of the steps
  with a mean KL(FP32 || engine) of at most 0.09 (measured 0.068 on B200 and
  0.059 on B300, TensorRT 11.5); the native runtime must pick the engine's
  token while its greedy text follows FP32. A free-running bf16 text may leave
  the FP32 text after one near tie, so it is not compared token by token.
  `lfm2.5-24b-a2b` (fp32, premerge) matches the FP32 `transformers` greedy
  tokens exactly.
