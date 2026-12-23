# OLMoE

`families/olmoe` builds a one-token cached decoder for `allenai/OLMoE-1B-7B-0924`
(16 layers, 64 experts, 8 active per token) and runs greedy text generation in the
native runtime.

## Precision

| `--precision` | What runs in that precision |
|---|---|
| `bf16` (default) | the attention projections, the expert GEMMs, the embedding and `lm_head` (bf16 checkpoint weights, bf16 GEMMs) |
| `fp32` | everything |

In both precisions the residual stream, the norms, the router and its top-k, the
rotary embedding, the attention scores and softmax and the KV cache stay fp32, so
the engine inputs and outputs are the same. The 8 selected experts are picked with
one dynamic slice per expert from the constant expert stacks.

Measured on TensorRT 11.5.0.63, `max_sequence_length` 256 (the default), the
engine driven like the native runtime (KV cache copied on the device after each
step): decode = one step at position 128; request = `The capital of France is`
plus 64 greedy tokens with a host argmax per step; median of 9 interleaved rounds.

| GPU | Build | Plan | Decode | Request |
|---|---|---|---|---|
| B200 | fp32, Gather (before) | 25.8 GiB | 4.64 ms | 320 ms |
| B200 | fp32, slices | 25.8 GiB | 3.61 ms | 249 ms |
| B200 | bf16, Gather | 13.1 GiB | 3.95 ms | 272 ms |
| B200 | bf16, slices (default) | 13.1 GiB | 2.80 ms | 194 ms |
| B300 | fp32, Gather (before) | 25.8 GiB | 4.47 ms | 309 ms |
| B300 | fp32, slices | 25.8 GiB | 3.77 ms | 262 ms |
| B300 | bf16, Gather | 13.1 GiB | 3.83 ms | 266 ms |
| B300 | bf16, slices (default) | 13.1 GiB | 2.99 ms | 207 ms |

Quality, teacher-forced over 48 held-out windows of 128 tokens (24 WikiText-2
test, 24 `cnn_dailymail` validation; 6096 predictions), against PyTorch FP32:

| Model | KL mean / p99 | Top-1 | Perplexity |
|---|---|---|---|
| PyTorch BF16 | 0.0014 / 0.014 | 98.2 % | 13.594 |
| fp32 engine | 0.0000 / 0.0000 | 100 % | 13.589 |
| bf16 engine (default) | 0.0007 / 0.008 | 98.2 % | 13.590 |

No non-finite logits in a scan of the held-out windows, four greedy prompts to the
full cache and four 256-token stress inputs (random ids, the largest ids, one
repeated token, a repeated sentence).

The premerge E2E case `olmoe-1b-7b-bf16-teacher-forced` feeds the FP32
`transformers` greedy tokens of 7 prompts (64 tokens each) through the bf16
engine and requires top-1 agreement >= 0.95 and mean KL(FP32 || engine) <= 0.003
(measured 0.993 / 0.0002 on B200); `olmoe-1b-7b-greedy` keeps the exact-token
check of the fp32 build.
